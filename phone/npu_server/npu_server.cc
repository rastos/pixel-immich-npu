// npu_server: keeps every model loaded on the Pixel 7 Pro NPU (NNAPI, google-edgetpu, NNAPI CPU disabled, FP16 allowed, delegate
// fallback OFF) and answers on a Unix stream socket.  Based on npu_multi.cc.  Protocol: docs/superpowers/plans/2026-12-08-phone-service.md
//
//   npu_server [--root DIR] [--sock PATH] [--floor MB] [--max-life SECONDS]
//
//   DIR (default $HOME/npu/server) holds models.json, models/, cache/ (NNAPI compile cache), canary/, log/.
//   Host copies of the weights are NOT dropped (the 6b "drop" options are deliberately absent).
//
// Rules implemented here:
//   * no inference on the CPU: every model must print "Replacing N out of N node(s) with delegate" (checked, else exit 2)
//   * one NPU run at a time (queue); one thread per connection, which also prepares the picture and reads and checks the result, and may put
//     the input in the model's tensor before its turn.  The worker takes the first job whose model has no unread result; a typed search goes first
//   * known-input check of every model at start and hourly when idle: cosine >= min_cos against the stored output, else exit 1
//   * any NNAPI error, or a run longer than 10 s: exit 1 at once, never retried in-process
//   * refuses to start / aborts the load if MemAvailable < floor (default 1200 MB)
// Exit codes: 0 normal (max-life / SIGTERM), 1 wrong result / NNAPI error / run too long, 2 configuration or load failure, 3 memory floor.
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#include <errno.h>
#include <float.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__ARM_NEON) && !defined(NPU_NO_NEON)
#include <arm_neon.h>
#define NPU_NEON 1
#endif

#include "tensorflow/lite/core/c/c_api.h"
#include "tensorflow/lite/core/c/c_api_experimental.h"
#include "tensorflow/lite/delegates/nnapi/nnapi_delegate_c_api.h"

// ------------------------------------------------------------------------------------------------ utilities
static double now_ms() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}
static std::string fmt(const char* f, ...) {
  char b[2048];
  va_list a;
  va_start(a, f);
  vsnprintf(b, sizeof b, f, a);
  va_end(a);
  return b;
}
static long kb_of(const char* file, const char* key) {
  FILE* f = fopen(file, "r");
  if (!f) return -1;
  char line[256];
  long v = -1;
  size_t n = strlen(key);
  while (fgets(line, sizeof line, f))
    if (!strncmp(line, key, n)) { sscanf(line + n, " %ld", &v); break; }
  fclose(f);
  return v;
}
static long avail_mb() { return kb_of("/proc/meminfo", "MemAvailable:") / 1024; }
static long swap_used_mb() { return (kb_of("/proc/meminfo", "SwapTotal:") - kb_of("/proc/meminfo", "SwapFree:")) / 1024; }
static long rss_mb() { return kb_of("/proc/self/status", "VmRSS:") / 1024; }

static std::mutex g_log_mu;
static void slog(const char* f, ...) {
  char b[4096];
  va_list a;
  va_start(a, f);
  vsnprintf(b, sizeof b, f, a);
  va_end(a);
  std::lock_guard<std::mutex> l(g_log_mu);
  time_t t = time(nullptr);
  struct tm tmv;
  localtime_r(&t, &tmv);
  printf("%02d:%02d:%02d %s\n", tmv.tm_hour, tmv.tm_min, tmv.tm_sec, b);
  fflush(stdout);
}
[[noreturn]] static void die(int code, const char* f, ...) {
  char b[2048];
  va_list a;
  va_start(a, f);
  vsnprintf(b, sizeof b, f, a);
  va_end(a);
  slog("FATAL exit %d: %s", code, b);
  _exit(code);
}

// ------------------------------------------------------------------------------------------------ buffers
// Tensors are copied through a few buffers that are kept and handed on, not allocated and zero-filled for each request: at most
// kPoolKeep of them and kPoolBytes in all stay between requests (about the largest picture of the three busiest connections).
struct Buf { std::unique_ptr<uint8_t[]> p; size_t cap = 0; };
static std::mutex g_pool_mu;
static std::vector<Buf> g_pool;
static const size_t kPoolKeep = 6, kPoolBytes = 40u << 20;
struct PooledBuf {
  Buf b;
  PooledBuf() {}
  explicit PooledBuf(size_t n) {
    {
      std::lock_guard<std::mutex> l(g_pool_mu);
      size_t pick = g_pool.size();
      for (size_t i = 0; i < g_pool.size(); i++)
        if (g_pool[i].cap >= n && (pick == g_pool.size() || g_pool[i].cap < g_pool[pick].cap)) pick = i;
      if (pick < g_pool.size()) { b = std::move(g_pool[pick]); g_pool.erase(g_pool.begin() + pick); return; }
    }
    b.cap = (n + 65535) & ~(size_t)65535;
    b.p.reset(new uint8_t[b.cap]);  // not zeroed
  }
  PooledBuf(PooledBuf&&) = default;
  PooledBuf& operator=(PooledBuf&& o) { give_back(); b = std::move(o.b); return *this; }
  ~PooledBuf() { give_back(); }
  uint8_t* data() const { return b.p.get(); }
  void give_back() {
    if (!b.p) return;
    std::lock_guard<std::mutex> l(g_pool_mu);
    g_pool.push_back(std::move(b));
    size_t total = 0;
    for (auto& x : g_pool) total += x.cap;
    while (g_pool.size() > kPoolKeep || total > kPoolBytes) {
      size_t drop = 0;  // the smallest when there are too many, the largest when they are too big
      for (size_t i = 1; i < g_pool.size(); i++)
        if (g_pool.size() > kPoolKeep ? g_pool[i].cap < g_pool[drop].cap : g_pool[i].cap > g_pool[drop].cap) drop = i;
      total -= g_pool[drop].cap;
      g_pool.erase(g_pool.begin() + drop);
    }
  }
};

// ------------------------------------------------------------------------------------------------ tiny JSON
struct Json {
  enum T { NUL, BOOL, NUM, STR, ARR, OBJ } t = NUL;
  bool b = false;
  double n = 0;
  std::string s;
  std::vector<Json> a;
  std::vector<std::pair<std::string, Json>> o;
  const Json* get(const char* k) const {
    for (auto& p : o) if (p.first == k) return &p.second;
    return nullptr;
  }
};
struct JParser {
  const char* p;
  const char* e;
  bool ok = true;
  void ws() { while (p < e && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++; }
  bool lit(const char* w) {
    size_t n = strlen(w);
    if ((size_t)(e - p) >= n && !strncmp(p, w, n)) { p += n; return true; }
    return false;
  }
  Json value(int depth) {
    Json j;
    if (depth > 16) { ok = false; return j; }
    ws();
    if (p >= e) { ok = false; return j; }
    char c = *p;
    if (c == '{') {
      p++; j.t = Json::OBJ; ws();
      if (p < e && *p == '}') { p++; return j; }
      for (;;) {
        ws();
        if (p >= e || *p != '"') { ok = false; return j; }
        std::string k = str();
        ws();
        if (p >= e || *p != ':') { ok = false; return j; }
        p++;
        Json v = value(depth + 1);
        if (!ok) return j;
        j.o.emplace_back(k, std::move(v));
        ws();
        if (p < e && *p == ',') { p++; continue; }
        if (p < e && *p == '}') { p++; return j; }
        ok = false; return j;
      }
    }
    if (c == '[') {
      p++; j.t = Json::ARR; ws();
      if (p < e && *p == ']') { p++; return j; }
      for (;;) {
        Json v = value(depth + 1);
        if (!ok) return j;
        j.a.push_back(std::move(v));
        ws();
        if (p < e && *p == ',') { p++; continue; }
        if (p < e && *p == ']') { p++; return j; }
        ok = false; return j;
      }
    }
    if (c == '"') { j.t = Json::STR; j.s = str(); return j; }
    if (lit("true")) { j.t = Json::BOOL; j.b = true; return j; }
    if (lit("false")) { j.t = Json::BOOL; j.b = false; return j; }
    if (lit("null")) { j.t = Json::NUL; return j; }
    char* endp = nullptr;
    std::string tmp(p, std::min<size_t>(e - p, 40));
    double d = strtod(tmp.c_str(), &endp);
    if (endp == tmp.c_str()) { ok = false; return j; }
    p += endp - tmp.c_str();
    j.t = Json::NUM; j.n = d;
    return j;
  }
  std::string str() {  // at opening quote
    std::string r;
    p++;
    while (p < e && *p != '"') {
      if (*p == '\\' && p + 1 < e) {
        p++;
        switch (*p) {
          case 'n': r += '\n'; break;
          case 't': r += '\t'; break;
          case 'r': r += '\r'; break;
          case 'u': r += '?'; p += 4; break;
          default: r += *p;
        }
        p++;
      } else r += *p++;
    }
    if (p >= e) { ok = false; return r; }
    p++;
    return r;
  }
};
static bool parse_json(const char* b, size_t n, Json& out) {
  JParser jp{b, b + n};
  out = jp.value(0);
  if (!jp.ok) return false;
  jp.ws();
  return jp.p == jp.e;
}
static std::string jesc(const std::string& s) {
  std::string r;
  for (unsigned char c : s) {
    if (c == '"' || c == '\\') { r += '\\'; r += c; }
    else if (c < 0x20) r += fmt("\\u%04x", c);
    else if (c > 0x7e) r += '?';
    else r += c;
  }
  return r;
}

// ------------------------------------------------------------------------------------------------ models
struct OutSpec {
  std::string name;
  std::vector<int64_t> shape;  // shape in the response (ONNX layout)
  const char* dtype = "f32";
  int tfl_index = 0;           // output tensor of the LAST piece that holds it
  bool transpose_ct = false;   // tflite [1,C,T] -> response [1,T,C]
};
struct Piece {
  std::string path, name;
  TfLiteModel* model = nullptr;
  TfLiteInterpreterOptions* opts = nullptr;
  TfLiteDelegate* del = nullptr;
  TfLiteInterpreter* it = nullptr;
  size_t in_bytes = 0;
  double load_ms = 0;
  std::string delegation;  // the "Replacing N out of N ..." line
};
struct Canary {
  std::string in_file;
  std::vector<std::string> out_files;
  double min_cos = 0.999;
  std::vector<uint8_t> in;
  std::vector<std::vector<float>> out;
};
// the job queue: the worker takes the first job whose model is not holding a result; a release wakes it
struct Job;
static std::mutex g_q_mu;
static std::condition_variable g_q_cv;
struct Model {
  std::string name;
  std::vector<Piece> pieces;
  bool in_i32 = false;           // input dtype
  std::vector<int64_t> in_shape;
  bool l2 = false;               // L2-normalise output 0 (the only output)
  std::vector<OutSpec> outs;
  // token-embedding input: ids [1,64] i32 -> rows of the table -> float tensor of embed_shape
  std::string embed_file;
  int64_t embed_rows = 0, embed_dim = 0;
  const float* embed = nullptr;
  Canary canary;
  // The result of a run stays in the model's own memory until it is read, so the model must not run again before that; others may.
  std::mutex result_mu;
  std::condition_variable result_cv;
  std::atomic<bool> result_unread{false};
  void hold() { std::lock_guard<std::mutex> l(result_mu); result_unread = true; }
  void release() {
    { std::lock_guard<std::mutex> l(result_mu); result_unread = false; }
    result_cv.notify_one();
    { std::lock_guard<std::mutex> l(g_q_mu); }  // not between the worker's look at the queue and its wait
    g_q_cv.notify_one();
  }
  void wait_read() { std::unique_lock<std::mutex> l(result_mu); result_cv.wait(l, [&] { return !result_unread; }); }
  // The input tensor of the first piece may be filled by a connection's thread before the job's turn (`precopy`), so the NPU does not wait for
  // the copy.  slot_job: the job whose input is in it and has not run; slot_copying: a thread is writing it; slot_running: the worker uses it.
  std::mutex slot_mu;
  std::condition_variable slot_cv;
  Job* slot_job = nullptr;
  bool slot_copying = false, slot_running = false;
  std::atomic<int> queued{0};  // jobs of the model in the queue: with one ahead, a copy for the next would be dropped
  double load_ms = 0;
  long mem_after_mb = 0;
};
static std::vector<std::unique_ptr<Model>> g_models;

static std::map<std::string, Model*> g_by_name;
static std::atomic<bool> g_ready{false};
static std::string g_not_ready_reason = "starting";
static long g_floor = 1200;
static std::string g_root, g_sock_path;

static int64_t prod(const std::vector<int64_t>& s) {
  int64_t n = 1;
  for (auto d : s) n *= d;
  return n;
}
static std::string shape_str(const std::vector<int64_t>& s) {
  std::string r = "[";
  for (size_t i = 0; i < s.size(); i++) r += (i ? "," : "") + std::to_string(s[i]);
  return r + "]";
}
static std::vector<char> read_file(const std::string& p) {
  std::vector<char> b;
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) die(2, "cannot open %s", p.c_str());
  fseek(f, 0, SEEK_END);
  b.resize(ftell(f));
  fseek(f, 0, SEEK_SET);
  if (fread(b.data(), 1, b.size(), f) != b.size()) die(2, "short read %s", p.c_str());
  fclose(f);
  return b;
}
static std::string token_of(const std::string& path) {  // same scheme as npu_chain/npu_multi, so their compile cache entries are reused
  FILE* f = fopen(path.c_str(), "rb");
  long n = 0;
  if (f) { fseek(f, 0, SEEK_END); n = ftell(f); fclose(f); }
  size_t s = path.find_last_of('/');
  return "npuchain_" + path.substr(s == std::string::npos ? 0 : s + 1) + "_" + std::to_string(n);
}

// stderr capture around interpreter creation: the TFLite delegate logs "Replacing N out of N node(s) ..." there.
static std::string capture_stderr_begin(int& saved, int& tmpfd) {
  fflush(stderr);
  saved = dup(2);
  std::string tmpl = g_root + "/log/cap.XXXXXX";
  std::vector<char> t(tmpl.begin(), tmpl.end());
  t.push_back(0);
  tmpfd = mkstemp(t.data());
  if (tmpfd >= 0) { unlink(t.data()); dup2(tmpfd, 2); }
  return "";
}
static std::string capture_stderr_end(int saved, int tmpfd) {
  fflush(stderr);
  std::string r;
  if (tmpfd >= 0) {
    off_t n = lseek(tmpfd, 0, SEEK_END);
    lseek(tmpfd, 0, SEEK_SET);
    r.resize(n);
    ssize_t got = read(tmpfd, &r[0], n);
    if (got < 0) got = 0;
    r.resize(got);
    close(tmpfd);
  }
  dup2(saved, 2);
  close(saved);
  return r;
}

static bool load_piece(Piece& p, const std::string& cache) {
  double t0 = now_ms();
  std::string tok = token_of(p.path);
  p.model = TfLiteModelCreateFromFile(p.path.c_str());
  if (!p.model) { slog("model load failed: %s", p.path.c_str()); return false; }
  p.opts = TfLiteInterpreterOptionsCreate();
  TfLiteInterpreterOptionsSetNumThreads(p.opts, 1);
  TfLiteNnapiDelegateOptions no = TfLiteNnapiDelegateOptionsDefault();
  no.accelerator_name = "google-edgetpu";
  no.cache_dir = cache.c_str();
  no.model_token = tok.c_str();
  no.disallow_nnapi_cpu = 1;
  no.allow_fp16 = 1;
  p.del = TfLiteNnapiDelegateCreate(&no);
  TfLiteInterpreterOptionsAddDelegate(p.opts, p.del);
  TfLiteInterpreterOptionsSetEnableDelegateFallback(p.opts, false);
  int saved = -1, tmpfd = -1;
  capture_stderr_begin(saved, tmpfd);
  p.it = TfLiteInterpreterCreate(p.model, p.opts);
  std::string cap = capture_stderr_end(saved, tmpfd);
  if (!p.it) { slog("interpreter creation (NNAPI delegate) failed: %s\n%s", p.path.c_str(), cap.c_str()); return false; }
  // proof that the whole graph is on the NPU
  size_t k = cap.find("Replacing ");
  int a = 0, b = 0, parts = 0;
  bool proven = false;
  while (k != std::string::npos) {
    size_t eol = cap.find('\n', k);
    std::string line = cap.substr(k, eol == std::string::npos ? std::string::npos : eol - k);
    if (sscanf(line.c_str(), "Replacing %d out of %d node(s) with delegate (TfLiteNnapiDelegate) node, yielding %d partitions", &a, &b, &parts) == 3) {
      if (a == b && parts == 1) { proven = true; p.delegation = line; }
      else { slog("NOT fully delegated: %s (%s)", p.path.c_str(), line.c_str()); return false; }
    }
    k = cap.find("Replacing ", k + 1);
  }
  if (!proven) { slog("no 'Replacing N out of N' line for %s; cannot prove NPU use. captured: %s", p.path.c_str(), cap.c_str()); return false; }
  if (TfLiteInterpreterAllocateTensors(p.it) != kTfLiteOk) { slog("allocate failed %s", p.path.c_str()); return false; }
  p.in_bytes = TfLiteTensorByteSize(TfLiteInterpreterGetInputTensor(p.it, 0));
  memset(TfLiteTensorData(TfLiteInterpreterGetInputTensor(p.it, 0)), 0, p.in_bytes);
  if (TfLiteInterpreterInvoke(p.it) != kTfLiteOk) { slog("first invoke failed %s", p.path.c_str()); return false; }
  p.load_ms = now_ms() - t0;
  return true;
}

// ------------------------------------------------------------------------------------------------ running a model
static std::atomic<int64_t> g_run_start_ns{0};  // watchdog: start of the run in progress, 0 = none
static int64_t mono_ns() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}
static void watchdog() {
  for (;;) {
    usleep(100 * 1000);
    int64_t s = g_run_start_ns.load();
    if (s && mono_ns() - s > 10LL * 1000000000LL) die(1, "an NPU run took more than 10 s");
  }
}

// How a picture sent as bytes (NHWC, RGB) becomes the numbers the model takes: v / div * mul - sub, each step rounded to float as numpy
// does it in Immich.  bgr: the planes change places.  pad127: columns at the right that are 127 all over are the padding of a text line,
// which is 0 for the model.
struct Norm { float div = 1, mul = 1, sub = 0; bool bgr = false, pad127 = false; };
static void bytes_to_float(const uint8_t* in, int64_t H, int64_t W, const Norm& n, float* out) {
  float lut[256];
  for (int i = 0; i < 256; i++) {
    volatile float v = (float)i;  // volatile: no fused multiply-subtract, which rounds differently
    v = v / n.div;
    v = v * n.mul;
    lut[i] = v - n.sub;
  }
  int64_t content = W;
  if (n.pad127)
    for (bool pad = true; content > 0; content--) {
      for (int64_t y = 0; pad && y < H; y++)
        for (int c = 0; c < 3; c++) pad &= in[(y * W + content - 1) * 3 + c] == 127;
      if (!pad) break;
    }
  const int a = n.bgr ? 2 : 0, b = n.bgr ? 0 : 2;
  for (int64_t y = 0; y < H; y++) {
    const uint8_t* s = in + y * W * 3;
    float* d = out + y * W * 3;
    for (int64_t x = 0; x < content; x++, s += 3, d += 3) { d[0] = lut[s[a]]; d[1] = lut[s[1]]; d[2] = lut[s[b]]; }
    std::fill(d, out + (y + 1) * W * 3, 0.f);
  }
}

struct RunResult {
  std::string err;  // non-empty: request error (not fatal)
  double ms = 0;
};
// executes on the worker (or loading) thread only; pre: the input is in the first piece's tensor already (slot_take)
// test-only options (off by default, announced loudly at start): fake delay / fake NaN in normal requests of one model, wrong canary reference, short canary interval
static std::string g_test_delay_model, g_test_nan_model, g_test_badref_model;
static std::atomic<bool> g_test_armed{false};  // set after READY so the start-up canaries are not touched
static bool ctc_best(const float* x, int64_t C, int64_t T, int32_t* index, float* share);
static void run_model(Model& m, const uint8_t* in, size_t in_len, RunResult& r, bool is_canary = false, bool pre = false) {
  static thread_local std::vector<float> emb;
  const void* cur = in;
  if (m.embed) {
    const int32_t* ids = (const int32_t*)in;
    int64_t n = prod(m.in_shape);
    emb.resize((size_t)n * m.embed_dim);
    for (int64_t i = 0; i < n; i++) {
      int32_t id = ids[i];
      if (id < 0 || id >= m.embed_rows) { r.err = fmt("token id %d at position %lld outside 0..%lld", id, (long long)i, (long long)m.embed_rows - 1); return; }
      memcpy(&emb[(size_t)i * m.embed_dim], m.embed + (size_t)id * m.embed_dim, m.embed_dim * 4);
    }
    cur = emb.data();
    in_len = emb.size() * 4;
  }
  if (in_len != m.pieces[0].in_bytes) { r.err = fmt("internal: input bytes %zu != %zu", in_len, m.pieces[0].in_bytes); return; }
  double t0 = now_ms();
  g_run_start_ns = mono_ns();
  for (size_t k = 0; k < m.pieces.size(); k++) {
    Piece& p = m.pieces[k];
    if (!(pre && k == 0)) memcpy(TfLiteTensorData(TfLiteInterpreterGetInputTensor(p.it, 0)), cur, p.in_bytes);  // `pre`: already there
    if (TfLiteInterpreterInvoke(p.it) != kTfLiteOk) die(1, "NNAPI invoke failed in %s (%s)", m.name.c_str(), p.name.c_str());
    cur = TfLiteTensorData(TfLiteInterpreterGetOutputTensor(p.it, 0));
  }
  if (!is_canary && g_test_armed && m.name == g_test_delay_model) { slog("TEST OPTION: fake 12 s delay inside a run of %s", m.name.c_str()); sleep(12); }
  g_run_start_ns = 0;
  r.ms = now_ms() - t0;
}
// Where the outputs of an answer go, in one block: each starts on a multiple of 16.
struct OutLayout { std::vector<size_t> off, len; size_t total = 0; };
static OutLayout out_layout(const Model& m, bool ctc) {
  OutLayout L;
  auto add = [&](size_t n) { L.off.push_back(L.total); L.len.push_back(n); L.total += (n + 15) & ~(size_t)15; };
  if (ctc) { add(m.outs[0].shape[1] * 4); add(m.outs[0].shape[1] * 4); }
  else for (auto& o : m.outs) add((size_t)prod(o.shape) * 4);
  return L;
}
// copies and checks in one pass; false when a value is NaN or infinite
static bool copy_finite(const float* s, float* d, size_t n) {
  int bad = 0;
  for (size_t i = 0; i < n; i++) { float v = s[i]; d[i] = v; bad |= !(fabsf(v) <= FLT_MAX); }
  return !bad;
}
// Copies the result of the last run out of the model's memory into `base` (laid out as `L`) and checks it; on the connection's thread,
// so the NPU can go on.  `base` may be memory that the client can change at any moment: nothing that is checked or computed is read back
// from it.
static void read_result(Model& m, uint8_t* base, const OutLayout& L, bool is_canary = false, bool ctc = false) {
  Piece& last = m.pieces.back();
  if (ctc) {  // the reader's answer instead of every class of every step: 8 bytes per step, not 73540
    const OutSpec& o = m.outs[0];
    const TfLiteTensor* t = TfLiteInterpreterGetOutputTensor(last.it, o.tfl_index);
    int64_t T = o.shape[1], C = o.shape[2];
    if (TfLiteTensorByteSize(t) != (size_t)(C * T) * 4) die(2, "output size mismatch in %s", m.name.c_str());
    std::vector<int32_t> index(T);
    std::vector<float> share(T);
    bool fine = ctc_best((const float*)TfLiteTensorData(t), C, T, index.data(), share.data());
    if (!fine || (g_test_armed && m.name == g_test_nan_model)) die(1, "non-finite value in the output of %s; not answering", m.name.c_str());
    memcpy(base + L.off[0], index.data(), T * 4);
    memcpy(base + L.off[1], share.data(), T * 4);
    return;
  }
  for (size_t oi = 0; oi < m.outs.size(); oi++) {
    const OutSpec& o = m.outs[oi];
    const TfLiteTensor* t = TfLiteInterpreterGetOutputTensor(last.it, o.tfl_index);
    size_t bytes = TfLiteTensorByteSize(t);
    if (bytes != L.len[oi]) die(2, "output size mismatch in %s: tensor %d has %zu bytes, declared %s", m.name.c_str(), o.tfl_index, bytes, shape_str(o.shape).c_str());
    const float* src = (const float*)TfLiteTensorData(t);
    // an embedding is finished (zero check, normalising) in memory of our own and then copied
    bool emb = oi == 0 && (m.l2 || m.name.compare(0, 5, "clip_") == 0 || m.name == "face_rec");
    std::vector<uint8_t> own(emb ? bytes : 0);
    float* dst = (float*)(emb ? own.data() : base + L.off[oi]);
    size_t n = bytes / 4;
    bool fine = true;
    if (o.transpose_ct) {  // tflite [1,C,T] -> [1,T,C]
      int64_t C = o.shape[2], T = o.shape[1];
      int bad = 0;
      for (int64_t c = 0; c < C; c++)
        for (int64_t tt = 0; tt < T; tt++) { float v = src[c * T + tt]; dst[tt * C + c] = v; bad |= !(fabsf(v) <= FLT_MAX); }
      fine = !bad;
    } else fine = copy_finite(src, dst, n);
    if (!is_canary && g_test_armed && m.name == g_test_nan_model && oi == 0) { slog("TEST OPTION: fake NaN in the output of %s", m.name.c_str()); fine = false; }
    if (!fine) {  // never answer with NaN/Inf
      size_t i = 0;
      while (i < n && std::isfinite(src[i])) i++;
      die(1, "non-finite value (%f) in output %zu of %s at element %zu; not answering", i < n ? src[i] : NAN, oi, m.name.c_str(), i);
    }
    if (emb) {
      double s0 = 0;
      for (size_t i = 0; i < n; i++) s0 += (double)dst[i] * dst[i];
      if (!(s0 > 0)) die(1, "zero-norm embedding from %s; not answering", m.name.c_str());  // an all-zero vector is a failed run
      if (m.l2) {
        double inv = 1.0 / std::max(sqrt(s0), 1e-12);
        for (size_t i = 0; i < n; i++) dst[i] = (float)(dst[i] * inv);
      }
      memcpy(base + L.off[oi], own.data(), bytes);
    }
  }
}

// What a greedy CTC reader needs of the logits [C][T] (class by class, as the NPU writes them): per step the best class and, where a
// character is read there (not blank = class 0, not a repeat of the step before), its softmax share, summed like Immich does over the
// classes within 16 of the best; 0 elsewhere.  The sum is made only for those steps, class by class in the same order, with the
// same expf.  Returns false when a logit is not finite.
static bool ctc_best(const float* x, int64_t C, int64_t T, int32_t* index, float* share) {
  std::vector<float> best(x, x + T), sum(T, 0.f);
  std::fill(index, index + T, 0);
  int bad = 0;
  int64_t t4 = 0;
#ifdef NPU_NEON
  t4 = T & ~(int64_t)3;
  uint32x4_t fine = vdupq_n_u32(~0u);
  const float32x4_t limit = vdupq_n_f32(3.4e38f);
  for (int64_t c = 0; c < C; c++) {
    const float* row = x + c * T;
    const int32x4_t cv = vdupq_n_s32((int32_t)c);
    for (int64_t t = 0; t < t4; t += 4) {
      float32x4_t v = vld1q_f32(row + t);
      fine = vandq_u32(fine, vcaleq_f32(v, limit));
      float32x4_t b = vld1q_f32(&best[t]);
      uint32x4_t gt = vcgtq_f32(v, b);
      if (vmaxvq_u32(gt)) {
        vst1q_f32(&best[t], vbslq_f32(gt, v, b));
        vst1q_s32(index + t, vbslq_s32(gt, cv, vld1q_s32(index + t)));
      }
    }
  }
  bad = vminvq_u32(fine) == 0;
#endif
  if (t4 < T)
    for (int64_t c = 0; c < C; c++) {
      const float* row = x + c * T;
      for (int64_t t = t4; t < T; t++) {
        bad |= !(fabsf(row[t]) <= 3.4e38f);
        if (row[t] > best[t]) { best[t] = row[t]; index[t] = (int32_t)c; }
      }
    }
  if (bad) return false;
  std::vector<char> read(T);
  std::vector<int32_t> steps;
  for (int64_t t = 0; t < T; t++)
    if ((read[t] = index[t] != 0 && (t == 0 || index[t] != index[t - 1]))) steps.push_back((int32_t)t);
#ifdef NPU_NEON
  std::vector<int32_t> blocks;  // groups of 4 steps with a step to read, each with its threshold and which of its steps count
  std::vector<float> limits;
  std::vector<uint32_t> counts;
  for (int64_t t = 0; t < t4; t += 4) {
    uint32_t any = 0;
    for (int k = 0; k < 4; k++) any |= read[t + k];
    if (!any) continue;
    blocks.push_back((int32_t)t);
    for (int k = 0; k < 4; k++) { limits.push_back(best[t + k] - 16.f); counts.push_back(read[t + k] ? ~0u : 0u); }
  }
  for (int64_t c = 0; c < C && !blocks.empty(); c++) {
    const float* row = x + c * T;
    for (size_t k = 0; k < blocks.size(); k++) {
      uint32x4_t m = vandq_u32(vcgtq_f32(vld1q_f32(row + blocks[k]), vld1q_f32(&limits[4 * k])), vld1q_u32(&counts[4 * k]));
      if (!vmaxvq_u32(m)) continue;
      for (int l = 0; l < 4; l++)
        if (m[l]) { int64_t t = blocks[k] + l; sum[t] += expf(row[t] - best[t]); }
    }
  }
#endif
  bool rest = false;  // steps outside the groups of 4
  for (int32_t t : steps) rest |= t >= t4;
  for (int64_t c = 0; c < C && rest; c++) {
    const float* row = x + c * T;
    for (int32_t t : steps)
      if (t >= t4 && row[t] > best[t] - 16.f) sum[t] += expf(row[t] - best[t]);
  }
  for (int64_t t = 0; t < T; t++) share[t] = read[t] ? 1.f / sum[t] : 0.f;
  return true;
}

static double cosine(const float* a, const float* b, size_t n) {
  double ab = 0, aa = 0, bb = 0;
  for (size_t i = 0; i < n; i++) { ab += (double)a[i] * b[i]; aa += (double)a[i] * a[i]; bb += (double)b[i] * b[i]; }
  if (aa <= 0 || bb <= 0) return aa == bb ? 1.0 : 0.0;
  return ab / sqrt(aa * bb);
}
// returns the worst cosine over the outputs; exits 1 when below min_cos
static bool slot_take(Model& m, Job* j);
static void slot_done(Model& m);
static double check_canary(Model& m, const char* when) {
  RunResult r;
  m.wait_read();
  slot_take(m, nullptr);
  run_model(m, m.canary.in.data(), m.canary.in.size(), r, true);
  slot_done(m);
  OutLayout L = out_layout(m, false);
  std::vector<uint8_t> out(L.total);
  if (r.err.empty()) read_result(m, out.data(), L, true);
  if (!r.err.empty()) die(1, "canary of %s could not run: %s", m.name.c_str(), r.err.c_str());
  double worst = 1.0;
  for (size_t i = 0; i < m.outs.size(); i++) {
    size_t n = L.len[i] / 4;
    if (m.canary.out[i].size() != n) die(2, "canary output %zu of %s has %zu floats, model gives %zu", i, m.name.c_str(), m.canary.out[i].size(), n);
    double c = cosine((const float*)(out.data() + L.off[i]), m.canary.out[i].data(), n);
    if (!(c == c)) c = -1;
    worst = std::min(worst, c);
  }
  if (!(worst >= m.canary.min_cos)) die(1, "canary check FAILED for %s (%s): cosine %.6f < %.4f", m.name.c_str(), when, worst, m.canary.min_cos);
  return worst;
}

// ------------------------------------------------------------------------------------------------ job queue
struct Job {
  Model* m = nullptr;
  PooledBuf in;
  size_t in_len = 0;
  RunResult res;
  double queued_ms = 0, wait_ms = 0;  // when it joined the queue; how long it then waited for the NPU
  std::mutex mu;
  std::condition_variable cv;
  bool done = false;
};
// On the connection's thread, before the job is queued: put the input in the tensor if nothing else uses it.  Only a copy: the job keeps
// its buffer, and runs from that if another run of the model comes first (`slot_take`).
static void precopy(Job& j) {
  Model& m = *j.m;
  if (m.embed || j.in_len != m.pieces[0].in_bytes || m.queued > 0) return;
  {
    std::lock_guard<std::mutex> l(m.slot_mu);
    if (m.slot_job || m.slot_copying || m.slot_running) return;
    m.slot_copying = true;
  }
  memcpy(TfLiteTensorData(TfLiteInterpreterGetInputTensor(m.pieces[0].it, 0)), j.in.data(), m.pieces[0].in_bytes);
  {
    std::lock_guard<std::mutex> l(m.slot_mu);
    m.slot_copying = false;
    m.slot_job = &j;
  }
  m.slot_cv.notify_all();
}
// The worker, before a run of `m` (j = null: a known-input check): true if j's input is in the tensor.  Whatever else is in it is dropped.
static bool slot_take(Model& m, Job* j) {
  std::unique_lock<std::mutex> l(m.slot_mu);
  m.slot_cv.wait(l, [&] { return !m.slot_copying; });
  bool pre = j && m.slot_job == j;
  m.slot_job = nullptr;
  m.slot_running = true;
  return pre;
}
static void slot_done(Model& m) {
  std::lock_guard<std::mutex> l(m.slot_mu);
  m.slot_running = false;
}
static std::deque<Job*> g_q;
static double g_last_canary_ms = 0;

// The first job whose model is not holding a result that is still to be read: one that is would make the NPU wait for a reader while a job
// of another model is ready.  Jobs of one model keep their order.  Under g_q_mu.
// A typed search (a person waits for it) is queued ahead of the other jobs, behind at most 4 typed ones that are ahead of it already, and
// is passed over by a job that has waited more than a second, so a flood of them starves nothing.
static bool is_typed(const Job* j) { return j->m->name == "clip_textual"; }
static std::deque<Job*>::iterator runnable() {
  auto ready = [](Job* j) { return !j->m->result_unread; };
  auto at = std::find_if(g_q.begin(), g_q.end(), ready);
  if (at != g_q.end() && is_typed(*at)) {
    auto old = at;
    for (auto it = at; it != g_q.end(); ++it)
      if (ready(*it) && (*it)->queued_ms < (*old)->queued_ms) old = it;
    if (now_ms() - (*old)->queued_ms > 1000) return old;
  }
  return at;
}
static void enqueue(Job* j) {  // under g_q_mu
  auto at = g_q.end();
  if (is_typed(j)) {
    at = g_q.begin();
    for (int n = 0; n < 4 && at != g_q.end() && is_typed(*at); n++) ++at;
  }
  g_q.insert(at, j);
}
static double g_canary_interval_s = 3600;  // normally one hour; shortened only by --test-canary-interval
static void worker() {
  size_t next = 0;           // next model of the running check cycle
  bool cycle = false, just_checked = false;
  double worst = 1.0;
  for (;;) {
    if (!cycle && now_ms() - g_last_canary_ms >= g_canary_interval_s * 1000.0) { cycle = true; next = 0; worst = 1.0; just_checked = false; }
    Job* j = nullptr;
    if (!(cycle && !just_checked)) {  // a due check goes first, then one job, then the next model: requests wait for at most one model's check
      std::unique_lock<std::mutex> l(g_q_mu);
      if (!cycle) g_q_cv.wait_for(l, std::chrono::seconds(2), [] { return runnable() != g_q.end(); });
      auto at = runnable();
      if (at != g_q.end()) { j = *at; j->m->queued--; g_q.erase(at); }
    }
    if (!j) {
      if (cycle) {
        worst = std::min(worst, check_canary(*g_models[next], "periodic"));
        just_checked = true;
        if (++next >= g_models.size()) {
          cycle = false;
          g_last_canary_ms = now_ms();
          slog("known-input check of all %zu models ok, worst cosine %.6f", g_models.size(), worst);
        }
      }
      continue;
    }
    just_checked = false;
    j->m->wait_read();
    j->wait_ms = now_ms() - j->queued_ms;
    bool pre = slot_take(*j->m, j);
    run_model(*j->m, j->in.data(), j->in_len, j->res, false, pre);
    slot_done(*j->m);
    if (j->res.err.empty()) j->m->hold();  // until the connection's thread has read it
    {
      std::lock_guard<std::mutex> l(j->mu);
      j->done = true;
      j->cv.notify_one();  // under the lock: the job is gone once its owner sees `done`
    }
  }
}

// ------------------------------------------------------------------------------------------------ socket I/O
static bool wait_fd(int fd, short ev, int timeout_ms) {
  pollfd p{fd, ev, 0};
  for (;;) {
    int r = poll(&p, 1, timeout_ms);
    if (r > 0) return true;
    if (r == 0) return false;
    if (errno != EINTR) return false;
  }
}
// timeout_ms < 0: wait forever for the first byte (idle connection); once started, every chunk must arrive within 15 s
static bool read_full(int fd, void* buf, size_t n, bool idle_first = false) {
  uint8_t* b = (uint8_t*)buf;
  size_t got = 0;
  while (got < n) {
    if (!wait_fd(fd, POLLIN, (idle_first && got == 0) ? -1 : 15000)) return false;
    ssize_t r = recv(fd, b + got, n - got, 0);
    if (r <= 0) { if (r < 0 && (errno == EINTR || errno == EAGAIN)) continue; return false; }
    got += r;
  }
  return true;
}
static bool skip_bytes(int fd, uint64_t n) {
  uint8_t tmp[65536];
  while (n) {
    size_t c = (size_t)std::min<uint64_t>(n, sizeof tmp);
    if (!read_full(fd, tmp, c)) return false;
    n -= c;
  }
  return true;
}
static bool write_full(int fd, const void* buf, size_t n) {
  const uint8_t* b = (const uint8_t*)buf;
  size_t sent = 0;
  while (sent < n) {
    if (!wait_fd(fd, POLLOUT, 15000)) return false;
    ssize_t r = send(fd, b + sent, n - sent, MSG_NOSIGNAL);
    if (r <= 0) { if (r < 0 && (errno == EINTR || errno == EAGAIN)) continue; return false; }
    sent += r;
  }
  return true;
}
// outputs: where each one is (`base` + L.off) and how long; in_shm: they are in the shared memory, so the header says where and no bytes follow
static bool respond(int fd, bool ok, const std::string& err, double ms, const std::vector<OutSpec>* specs, const OutLayout* L = nullptr, const uint8_t* base = nullptr,
                    bool in_shm = false, double wait_ms = 0, double at_ms = -1) {
  std::string h = fmt("{\"ok\":%s,\"error\":", ok ? "true" : "false");
  h += err.empty() ? "null" : "\"" + jesc(err) + "\"";
  h += fmt(",\"ms\":%.3f,\"wait_ms\":%.3f", ms, wait_ms);
  if (at_ms >= 0) h += fmt(",\"at_ms\":%.3f", at_ms);  // when the job joined the queue, on this machine's monotonic clock
  h += ",\"outputs\":[";
  if (specs)
    for (size_t i = 0; i < specs->size(); i++) {
      h += fmt("%s{\"name\":\"%s\",\"shape\":%s,\"dtype\":\"%s\"", i ? "," : "", jesc((*specs)[i].name).c_str(), shape_str((*specs)[i].shape).c_str(), (*specs)[i].dtype);
      if (in_shm) h += fmt(",\"offset\":%zu", L->off[i]);
      h += "}";
    }
  h += "]}";
  uint32_t hl = (uint32_t)h.size();
  std::string buf((const char*)&hl, 4);
  buf += h;
  if (!write_full(fd, buf.data(), buf.size())) return false;
  if (L && !in_shm)
    for (size_t i = 0; i < L->off.size(); i++)
      if (!write_full(fd, base + L->off[i], L->len[i])) return false;
  return true;
}

// The first 4 bytes of a request, which may come with a file descriptor (the memory file of `_shm`).  Any others that come along are closed.
static bool read_len(int fd, uint32_t* hl, int* got_fd) {
  uint8_t* b = (uint8_t*)hl;
  size_t got = 0;
  while (got < 4) {
    if (!wait_fd(fd, POLLIN, got == 0 ? -1 : 15000)) return false;
    iovec iov{b + got, 4 - got};
    alignas(cmsghdr) char cbuf[CMSG_SPACE(sizeof(int) * 4)];
    msghdr mh{};
    mh.msg_iov = &iov;
    mh.msg_iovlen = 1;
    mh.msg_control = cbuf;
    mh.msg_controllen = sizeof cbuf;
    ssize_t r = recvmsg(fd, &mh, MSG_CMSG_CLOEXEC);
    if (r <= 0) { if (r < 0 && (errno == EINTR || errno == EAGAIN)) continue; return false; }
    for (cmsghdr* c = CMSG_FIRSTHDR(&mh); c; c = CMSG_NXTHDR(&mh, c)) {
      if (c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS) continue;
      size_t k = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
      for (size_t i = 0; i < k; i++) {
        int f = ((int*)CMSG_DATA(c))[i];
        if (*got_fd < 0) *got_fd = f; else close(f);
      }
    }
    got += r;
  }
  return true;
}
struct Fd {
  int v = -1;
  ~Fd() { if (v >= 0) close(v); }
};
// Maps a memory file that a client passed.  Only what the file really is counts: sealed against shrinking (else a client could cut it
// short and the first access would be a SIGBUS), its size from fstat, a size of its own limits.
static const size_t kShmMin = 16 << 10, kShmMax = 64u << 20;
static bool map_shm(int fd, uint8_t** base, size_t* size, std::string& err) {
  int seals = fcntl(fd, F_GET_SEALS);
  if (seals < 0 || !(seals & F_SEAL_SHRINK)) { err = "the memory file cannot be sealed against shrinking"; return false; }
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || (uint64_t)st.st_size < kShmMin || (uint64_t)st.st_size > kShmMax) { err = "the memory file has a size that is not accepted"; return false; }
  void* p = mmap(nullptr, st.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED) { err = "the memory file cannot be mapped"; return false; }
  *base = (uint8_t*)p;
  *size = st.st_size;
  return true;
}

static const uint64_t kMaxRequestBytes = 256ull << 20;
static std::atomic<int> g_conns{0};

static void handle_conn(int fd) {
  g_conns++;
  // Less priority than the worker: a connection's thread woken at the end of a run (to read the result) took the core from the worker and
  // delayed the next run by 2% of the time; measured: gap between runs 2.3% -> 0.1%, every nice value from 5 to 19 closes it, 5 only partly.
  setpriority(PRIO_PROCESS, gettid(), 10);
  uint8_t* shm = nullptr;  // the memory file of this connection, once the client has passed one
  size_t shm_size = 0;
  for (;;) {
    uint32_t hl;
    Fd rfd;
    if (!read_len(fd, &hl, &rfd.v)) break;
    if (hl > 65536) {
      if (hl > (16u << 20)) break;
      // read it (bounded) to learn how many tensor bytes follow, so the connection stays in step; if it does not parse, none are assumed
      std::vector<char> big(hl);
      if (!read_full(fd, big.data(), hl)) break;
      uint64_t follow = 0;
      Json bh;
      if (parse_json(big.data(), big.size(), bh) && bh.t == Json::OBJ && bh.get("inputs") && bh.get("inputs")->t == Json::ARR) {
        for (auto& e : bh.get("inputs")->a) {
          const Json* sh = e.get("shape");
          if (!sh || sh->t != Json::ARR || e.get("offset")) { follow = 0; break; }  // in shared memory: no bytes follow
          uint64_t n = 4;
          for (auto& d : sh->a) n *= (d.n > 0 && d.n < 1e9) ? (uint64_t)d.n : 0;
          follow += n;
        }
        if (follow > kMaxRequestBytes) follow = 0;
      }
      if (follow && !skip_bytes(fd, follow)) break;
      if (!respond(fd, false, fmt("header of %u bytes is over the 64 KiB limit", hl), 0, nullptr)) break;
      continue;
    }
    std::vector<char> hb(hl);
    if (hl && !read_full(fd, hb.data(), hl)) break;
    Json h;
    if (!parse_json(hb.data(), hb.size(), h) || h.t != Json::OBJ) { respond(fd, false, "header is not a JSON object", 0, nullptr); break; }
    const Json* jm = h.get("model");
    const Json* ji = h.get("inputs");
    if (!jm || jm->t != Json::STR) { respond(fd, false, "header has no model name", 0, nullptr); break; }
    if (jm->s == "_shm") {  // the client passes a memory file for this connection; a refusal leaves it on the socket transfer
      std::string err;
      if (shm) err = "this connection has a memory file already";
      else if (rfd.v < 0) err = "no memory file came with the request";
      else map_shm(rfd.v, &shm, &shm_size, err);
      if (!respond(fd, err.empty(), err, 0, nullptr)) break;
      continue;
    }
    struct In { std::vector<int64_t> shape; bool i32, u8; Norm norm; bool in_shm = false; uint64_t off = 0; };
    std::vector<In> ins;
    uint64_t total = 0;      // bytes that follow on the socket
    bool bad = false, mixed = false;
    if (ji) {
      if (ji->t != Json::ARR) bad = true;
      else
        for (auto& e : ji->a) {
          const Json* js = e.get("shape");
          const Json* jd = e.get("dtype");
          if (e.t != Json::OBJ || !js || js->t != Json::ARR || !jd || jd->t != Json::STR || (jd->s != "f32" && jd->s != "i32" && jd->s != "u8")) { bad = true; break; }
          In in;
          in.i32 = jd->s == "i32";
          in.u8 = jd->s == "u8";
          if (in.u8) {
            const Json* jn = e.get("norm");
            if (!jn || jn->t != Json::OBJ) { bad = true; break; }
            auto num = [&](const char* k, float& v) { const Json* x = jn->get(k); if (x && x->t == Json::NUM) v = (float)x->n; };
            num("div", in.norm.div); num("mul", in.norm.mul); num("sub", in.norm.sub);
            in.norm.bgr = jn->get("bgr") && jn->get("bgr")->b;
            in.norm.pad127 = jn->get("pad127") && jn->get("pad127")->b;
          }
          uint64_t el = 1;
          for (auto& d : js->a) {
            if (d.t != Json::NUM || d.n < 0 || d.n > 1e9 || d.n != floor(d.n)) { bad = true; break; }
            in.shape.push_back((int64_t)d.n);
            el *= (uint64_t)d.n;
            if (el > kMaxRequestBytes) { bad = true; break; }
          }
          if (bad) break;
          uint64_t bytes = in.u8 ? el : el * 4;
          if (const Json* jo = e.get("offset")) {  // in the memory file: where, checked against the mapping's real size
            if (jo->t != Json::NUM || jo->n < 0 || jo->n > 1e9 || jo->n != floor(jo->n) || (uint64_t)jo->n % 4) { bad = true; break; }
            in.in_shm = true;
            in.off = (uint64_t)jo->n;
            if (!shm || in.off > shm_size || bytes > shm_size - in.off) { bad = true; break; }
          } else total += bytes;
          if (total > kMaxRequestBytes) { bad = true; break; }
          ins.push_back(in);
        }
      if (!bad && !ins.empty())
        for (auto& e : ins) if (e.in_shm != ins[0].in_shm) { mixed = true; bad = true; }  // all or none
    }
    if (bad) {
      bool in_shm_mode = !mixed && ji && ji->t == Json::ARR && !ji->a.empty() && ji->a[0].get("offset");
      if (in_shm_mode) {  // nothing follows on the socket, so the connection stays in step
        if (!respond(fd, false, shm ? "the inputs do not fit the memory file" : "no memory file on this connection", 0, nullptr)) break;
        continue;
      }
      respond(fd, false, "malformed or oversized inputs description; closing", 0, nullptr);
      break;
    }
    PooledBuf raw;  // what came on the socket
    if (total) {
      raw = PooledBuf(total);
      if (!read_full(fd, raw.data(), total)) break;  // tensor bytes did not arrive: close
    }
    const std::string& name = jm->s;
    if (name == "_health") {
      if (g_ready) { if (!respond(fd, true, "", 0, nullptr)) break; }
      else if (!respond(fd, false, "not ready: " + g_not_ready_reason, 0, nullptr)) break;
      continue;
    }
    auto it = g_by_name.find(name);
    if (it == g_by_name.end()) { if (!respond(fd, false, "unknown model '" + name + "'", 0, nullptr)) break; continue; }
    Model* m = it->second;
    if (!g_ready) { if (!respond(fd, false, "not ready: " + g_not_ready_reason, 0, nullptr)) break; continue; }
    if (ins.size() != 1) { if (!respond(fd, false, fmt("model %s takes 1 input, got %zu", name.c_str(), ins.size()), 0, nullptr)) break; continue; }
    if (ins[0].i32 != m->in_i32 || ins[0].shape != m->in_shape) {
      if (!respond(fd, false, fmt("wrong input for %s: got %s %s, expected %s %s", name.c_str(), ins[0].i32 ? "i32" : ins[0].u8 ? "u8" : "f32", shape_str(ins[0].shape).c_str(), m->in_i32 ? "i32" : "f32",
                                  shape_str(m->in_shape).c_str()), 0, nullptr))
        break;
      continue;
    }
    // the input as the model takes it, in memory of our own: from the socket's bytes or straight from the memory file
    const uint8_t* src = ins[0].in_shm ? shm + ins[0].off : raw.data();
    PooledBuf in;
    size_t in_len;
    if (ins[0].u8) {  // on this connection's thread, so the NPU does not wait for it
      if (m->in_shape.size() != 4 || m->in_shape[0] != 1 || m->in_shape[3] != 3) { if (!respond(fd, false, name + " takes no picture", 0, nullptr)) break; continue; }
      in_len = (size_t)prod(m->in_shape) * 4;
      in = PooledBuf(in_len);
      bytes_to_float(src, m->in_shape[1], m->in_shape[2], ins[0].norm, (float*)in.data());
    } else {
      in_len = (size_t)prod(m->in_shape) * 4;
      if (ins[0].in_shm) { in = PooledBuf(in_len); memcpy(in.data(), src, in_len); }
      else in = std::move(raw);
    }
    bool ctc = false;
    if (const Json* jr = h.get("reduce")) {  // optional; a request without it gets every output in full
      if (jr->t != Json::STR || jr->s != "ctc" || m->outs.size() != 1 || !m->outs[0].transpose_ct) {
        if (!respond(fd, false, "this reduce is not available for " + name, 0, nullptr)) break;
        continue;
      }
      ctc = true;
    }
    std::vector<OutSpec> best;
    if (ctc) {
      best.resize(2);
      best[0].name = "ctc_indices"; best[0].dtype = "i32";
      best[1].name = "ctc_confidence";
      best[0].shape = best[1].shape = {1, m->outs[0].shape[1]};
    }
    Job job;
    job.m = m;
    job.in = std::move(in);
    job.in_len = in_len;
    precopy(job);
    job.queued_ms = now_ms();
    {
      std::lock_guard<std::mutex> l(g_q_mu);
      enqueue(&job);
      m->queued++;
    }
    g_q_cv.notify_one();
    {
      std::unique_lock<std::mutex> l(job.mu);
      job.cv.wait(l, [&] { return job.done; });
    }
    job.in = PooledBuf();  // not needed any more
    bool ok;
    if (!job.res.err.empty()) ok = respond(fd, false, job.res.err, 0, nullptr);
    else {
      OutLayout L = out_layout(*m, ctc);
      bool to_shm = shm && L.total <= shm_size;
      PooledBuf out;
      uint8_t* dst = shm;
      if (!to_shm) { out = PooledBuf(L.total); dst = out.data(); }
      read_result(*m, dst, L, false, ctc);
      m->release();
      ok = respond(fd, true, "", job.res.ms, ctc ? &best : &m->outs, &L, dst, to_shm, job.wait_ms, job.queued_ms);
    }
    if (!ok) break;
  }
  if (shm) munmap(shm, shm_size);
  close(fd);
  g_conns--;
}

static void accept_loop(int ls) {
  for (;;) {
    int fd = accept(ls, nullptr, nullptr);
    if (fd < 0) { if (errno == EINTR) continue; usleep(10000); continue; }
    if (g_conns > 64) { close(fd); continue; }
    std::thread(handle_conn, fd).detach();
  }
}

// ------------------------------------------------------------------------------------------------ setup
static int listen_socket(const std::string& path) {
  size_t s = path.find_last_of('/');
  if (s != std::string::npos) { std::string d = path.substr(0, s); mkdir(d.c_str(), 0700); chmod(d.c_str(), 0700); }
  sockaddr_un a{};
  a.sun_family = AF_UNIX;
  if (path.size() >= sizeof a.sun_path) die(2, "socket path too long");
  strcpy(a.sun_path, path.c_str());
  // another instance alive?  then do not start.  A stale socket file (nothing listens) is replaced.
  int probe = socket(AF_UNIX, SOCK_STREAM, 0);
  if (connect(probe, (sockaddr*)&a, sizeof a) == 0) die(2, "another npu_server already listens on %s", path.c_str());
  close(probe);
  unlink(path.c_str());
  int ls = socket(AF_UNIX, SOCK_STREAM, 0);
  umask(0177);
  if (bind(ls, (sockaddr*)&a, sizeof a) != 0) die(2, "bind %s: %s", path.c_str(), strerror(errno));
  chmod(path.c_str(), 0600);
  if (listen(ls, 64) != 0) die(2, "listen: %s", strerror(errno));
  return ls;
}

static std::vector<int64_t> jshape(const Json* j) {
  std::vector<int64_t> r;
  if (!j || j->t != Json::ARR) die(2, "models.json: shape expected");
  for (auto& d : j->a) r.push_back((int64_t)d.n);
  return r;
}
static std::string jstr(const Json* j, const char* what) {
  if (!j || j->t != Json::STR) die(2, "models.json: string '%s' expected", what);
  return j->s;
}

static std::atomic<bool> g_loading{true};
static std::atomic<long> g_min_seg{1L << 40}, g_min_all{1L << 40};  // lowest MemAvailable seen by the load monitor (since the last log line / overall)
static void load_monitor() {  // abort the load, not the phone, when memory runs out
  while (g_loading) {
    usleep(100 * 1000);
    long a = avail_mb();
    if (a >= 0) {
      if (a < g_min_seg) g_min_seg = a;
      if (a < g_min_all) g_min_all = a;
    }
    if (a >= 0 && a < g_floor) die(3, "MemAvailable %ld MB < floor %ld MB while loading", a, g_floor);
  }
}

int main(int argc, char** argv) {
  const char* home = getenv("HOME");
  g_root = std::string(home ? home : ".") + "/npu/server";
  g_sock_path = std::string(home ? home : ".") + "/npu/run/npu.sock";
  int max_life = 0;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto nx = [&]() { if (i + 1 >= argc) die(2, "missing value after %s", a.c_str()); return std::string(argv[++i]); };
    if (a == "--root") g_root = nx();
    else if (a == "--sock") g_sock_path = nx();
    else if (a == "--floor") g_floor = atol(nx().c_str());
    else if (a == "--max-life") max_life = atoi(nx().c_str());
    else if (a == "--test-canary-interval") g_canary_interval_s = atof(nx().c_str());
    else if (a == "--test-delay") g_test_delay_model = nx();
    else if (a == "--test-nan") g_test_nan_model = nx();
    else if (a == "--test-bad-canary") g_test_badref_model = nx();
    else die(2, "unknown argument %s", a.c_str());
  }
  if (g_canary_interval_s != 3600 || !g_test_delay_model.empty() || !g_test_nan_model.empty() || !g_test_badref_model.empty())
    slog("!!!!!! TEST OPTIONS ON (canary interval %.0f s, fake delay '%s', fake NaN '%s', wrong canary reference '%s'): NOT FOR PRODUCTION !!!!!!", g_canary_interval_s,
         g_test_delay_model.c_str(), g_test_nan_model.c_str(), g_test_badref_model.c_str());
  signal(SIGPIPE, SIG_IGN);
  signal(SIGTERM, [](int) { _exit(0); });
  mkdir((g_root + "/log").c_str(), 0700);
  long av0 = avail_mb(), sw0 = swap_used_mb();
  slog("npu_server start: root %s sock %s floor %ld MB, MemAvailable %ld MB, swap used %ld MB", g_root.c_str(), g_sock_path.c_str(), g_floor, av0, sw0);
  if (av0 < g_floor) die(3, "MemAvailable %ld MB is already under the floor %ld MB", av0, g_floor);

  auto cfgb = read_file(g_root + "/models.json");
  Json cfg;
  if (!parse_json(cfgb.data(), cfgb.size(), cfg)) die(2, "models.json does not parse");
  const Json* jm = cfg.get("models");
  if (!jm || jm->t != Json::ARR) die(2, "models.json: no models array");
  std::string mdir = g_root + "/" + (cfg.get("models_dir") ? cfg.get("models_dir")->s : "models");
  std::string cache = g_root + "/" + (cfg.get("cache_dir") ? cfg.get("cache_dir")->s : "cache");
  mkdir(cache.c_str(), 0700);
  for (auto& e : jm->a) {
    auto m = std::make_unique<Model>();
    m->name = jstr(e.get("name"), "name");
    for (auto& f : e.get("pieces")->a) {
      Piece p;
      p.path = mdir + "/" + f.s;
      p.name = f.s.substr(0, f.s.find('.'));
      m->pieces.push_back(p);
    }
    const Json* in = e.get("input");
    m->in_i32 = jstr(in->get("dtype"), "input.dtype") == "i32";
    m->in_shape = jshape(in->get("shape"));
    if (const Json* em = e.get("embed")) {
      m->embed_file = mdir + "/" + jstr(em->get("table"), "embed.table");
      m->embed_rows = (int64_t)em->get("rows")->n;
      m->embed_dim = (int64_t)em->get("dim")->n;
    }
    m->l2 = e.get("l2") && e.get("l2")->b;
    for (auto& o : e.get("outputs")->a) {
      OutSpec s;
      s.name = jstr(o.get("name"), "output.name");
      s.shape = jshape(o.get("shape"));
      s.tfl_index = (int)o.get("tflite_index")->n;
      s.transpose_ct = o.get("transpose_ct") && o.get("transpose_ct")->b;
      m->outs.push_back(s);
    }
    const Json* cn = e.get("canary");
    if (!cn) die(2, "models.json: model %s has no canary", m->name.c_str());
    m->canary.in_file = g_root + "/" + jstr(cn->get("input"), "canary.input");
    for (auto& f : cn->get("outputs")->a) m->canary.out_files.push_back(g_root + "/" + f.s);
    if (cn->get("min_cos")) m->canary.min_cos = cn->get("min_cos")->n;
    if (m->canary.out_files.size() != m->outs.size()) die(2, "models.json: %s canary outputs != outputs", m->name.c_str());
    g_by_name[m->name] = m.get();
    g_models.push_back(std::move(m));
  }

  int ls = listen_socket(g_sock_path);
  std::thread(accept_loop, ls).detach();
  std::thread(watchdog).detach();
  std::thread(load_monitor).detach();
  if (max_life > 0)
    std::thread([max_life] { sleep(max_life); slog("max-life %d s reached, exiting", max_life); _exit(0); }).detach();

  double tl0 = now_ms();
  for (auto& mp : g_models) {
    Model& m = *mp;
    double t0 = now_ms();
    g_not_ready_reason = "loading " + m.name;
    if (!m.embed_file.empty()) {
      int fd = open(m.embed_file.c_str(), O_RDONLY);
      struct stat st;
      if (fd < 0 || fstat(fd, &st) != 0) die(2, "cannot open %s", m.embed_file.c_str());
      if ((int64_t)st.st_size != m.embed_rows * m.embed_dim * 4) die(2, "%s has %lld bytes, expected %lld", m.embed_file.c_str(), (long long)st.st_size, (long long)(m.embed_rows * m.embed_dim * 4));
      void* mp2 = mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
      if (mp2 == MAP_FAILED) die(2, "mmap of the token table failed");
      madvise(mp2, st.st_size, MADV_RANDOM);
      m.embed = (const float*)mp2;
    }
    for (auto& p : m.pieces)
      if (!load_piece(p, cache)) die(2, "loading %s failed", p.path.c_str());
    // output sizes must match the declaration
    Piece& last = m.pieces.back();
    for (auto& o : m.outs) {
      if (o.tfl_index >= TfLiteInterpreterGetOutputTensorCount(last.it)) die(2, "%s: output index %d does not exist", m.name.c_str(), o.tfl_index);
      size_t b = TfLiteTensorByteSize(TfLiteInterpreterGetOutputTensor(last.it, o.tfl_index));
      if (b != (size_t)prod(o.shape) * 4) die(2, "%s: output %d has %zu bytes, declared %s", m.name.c_str(), o.tfl_index, b, shape_str(o.shape).c_str());
    }
    if (!m.embed && m.pieces[0].in_bytes != (size_t)prod(m.in_shape) * 4) die(2, "%s: input bytes %zu != declared %s", m.name.c_str(), m.pieces[0].in_bytes, shape_str(m.in_shape).c_str());
    auto cin = read_file(m.canary.in_file);
    m.canary.in.assign(cin.begin(), cin.end());
    if (m.canary.in.size() != (size_t)prod(m.in_shape) * 4) die(2, "%s: canary input has %zu bytes", m.name.c_str(), m.canary.in.size());
    for (auto& f : m.canary.out_files) {
      auto b = read_file(f);
      m.canary.out.emplace_back((const float*)b.data(), (const float*)b.data() + b.size() / 4);
    }
    m.load_ms = now_ms() - t0;
    m.mem_after_mb = avail_mb();
    slog("loaded %-18s %2zu piece(s) %7.0f ms  MemAvailable %5ld MB (lowest during load %ld)  swap used %5ld MB  rss %ld MB  | %s", m.name.c_str(), m.pieces.size(), m.load_ms, m.mem_after_mb, (long)g_min_seg,
         swap_used_mb(), rss_mb(), m.pieces[0].delegation.c_str());
    g_min_seg = 1L << 40;
    if (m.mem_after_mb < g_floor) die(3, "MemAvailable %ld MB under the floor %ld MB after %s", m.mem_after_mb, g_floor, m.name.c_str());
  }
  g_not_ready_reason = "known-input check";
  double worst_all = 1.0;
  for (auto& m : g_models) {
    double c = check_canary(*m, "start");
    worst_all = std::min(worst_all, c);
    slog("canary %-18s cosine %.6f", m->name.c_str(), c);
  }
  g_loading = false;
  g_last_canary_ms = now_ms();
  std::thread(worker).detach();
  if (!g_test_badref_model.empty()) {
    auto it = g_by_name.find(g_test_badref_model);
    if (it == g_by_name.end()) die(2, "--test-bad-canary: unknown model %s", g_test_badref_model.c_str());
    auto& ref = it->second->canary.out[0];
    std::reverse(ref.begin(), ref.end());
    for (size_t i = 0; i < ref.size(); i += 2) ref[i] = -ref[i];
    slog("TEST OPTION: canary reference of %s corrupted", g_test_badref_model.c_str());
  }
  g_test_armed = true;
  g_ready = true;
  slog("READY: %zu models, load %.1f s, MemAvailable %ld MB (drop %ld MB), swap used %ld MB (growth %ld MB), rss %ld MB, lowest MemAvailable during load %ld MB, worst canary cosine %.6f", g_models.size(), (now_ms() - tl0) / 1000,
       avail_mb(), av0 - avail_mb(), swap_used_mb(), swap_used_mb() - sw0, rss_mb(), (long)g_min_all, worst_all);
  for (;;) pause();
}
