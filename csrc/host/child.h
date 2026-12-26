#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace tyloi::host {

// Starts and manages an Engine child process. No shell is involved.
//
// The child's standard streams are wired before it runs:
//   fd 0  stdin   bidirectional control channel (parent end: `control`)
//   fd 1  stdout  bidirectional inference channel (parent end: `inference`)
//   fd 2  stderr  log channel, parent reads it (parent end: `logs`)
// No other descriptor or handle is inherited by the child. The child is
// expected to dup these descriptors at startup and then redirect them and
// watch for EOF itself.
//
// The constructor spawns the process or throws std::system_error. The
// destructor force-kills an unreaped child and closes `control`, `inference`
// and `logs`, so the caller must not close them (or the child) beforehand.
class Child {
  public:
    Child(const std::string& executable, const std::vector<std::string>& args,
          const std::map<std::string, std::string>& environment);
    ~Child();
    Child(const Child&) = delete;
    Child& operator=(const Child&) = delete;

    int control;   // Parent end of the bidirectional control channel (child stdin).
    int inference; // Parent end of the bidirectional inference channel (child stdout).
    int logs;      // Parent end that reads the child's stderr.
    int pid;       // OS process id of the child.

    // Force-terminates the child. Safe to call concurrently from any thread;
    // a no-op once the child has been reaped.
    void kill();

    // Waits for the child to exit and reaps it, returning the exit code
    // (128 + signal number if it was terminated by a signal). Repeated calls
    // return the same code.
    int wait();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tyloi::host