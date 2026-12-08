// sockcat PATH: copy stdin to the Unix stream socket PATH and the socket to stdout (binary safe). Test helper so the PC can talk to
// npu.sock through an ssh session (plink ... sockcat PATH).  Exits when the socket closes.
#include <poll.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <stdio.h>
#include <errno.h>
int main(int argc, char** argv) {
  if (argc < 2) return 2;
  int s = socket(AF_UNIX, SOCK_STREAM, 0);
  sockaddr_un a{};
  a.sun_family = AF_UNIX;
  strncpy(a.sun_path, argv[1], sizeof a.sun_path - 1);
  if (connect(s, (sockaddr*)&a, sizeof a) != 0) { fprintf(stderr, "SOCKCAT_CONNECT_FAILED %s\n", strerror(errno)); return 3; }
  char buf[65536];
  bool in_open = true;
  for (;;) {
    pollfd p[2] = {{s, POLLIN, 0}, {0, (short)(in_open ? POLLIN : 0), 0}};
    if (poll(p, 2, -1) < 0) { if (errno == EINTR) continue; return 4; }
    if (p[0].revents & (POLLIN | POLLHUP | POLLERR)) {
      ssize_t n = read(s, buf, sizeof buf);
      if (n <= 0) return 0;
      for (ssize_t o = 0; o < n;) { ssize_t w = write(1, buf + o, n - o); if (w <= 0) return 5; o += w; }
    }
    if (in_open && (p[1].revents & (POLLIN | POLLHUP))) {
      ssize_t n = read(0, buf, sizeof buf);
      if (n <= 0) { in_open = false; shutdown(s, SHUT_WR); continue; }
      for (ssize_t o = 0; o < n;) { ssize_t w = write(s, buf + o, n - o); if (w <= 0) return 6; o += w; }
    }
  }
}
