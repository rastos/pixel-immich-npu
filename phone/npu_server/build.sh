#!/data/data/com.termux/files/usr/bin/bash
# Build on the phone (Termux clang). Needs ~/npu/server/inc (headers of the TensorFlow Lite 2.16.1 AAR) and ~/npu/server/lib/libtensorflowlite_jni.so
# (jni/arm64-v8a of org.tensorflow:tensorflow-lite:2.16.1 from Maven Central; sha256 a4f950eb...c7446623). The AAR's .so exports the C API.
# Run it under the shared lock (compiling counts as a phone run).
cd ~/npu/server || exit 1
clang++ -O2 -std=c++17 -I inc npu_server.cc -L lib -ltensorflowlite_jni -pthread -Wl,-rpath,$HOME/npu/server/lib -o npu_server && \
clang++ -O2 -std=c++17 sockcat.cc -o sockcat && echo BUILD_OK
