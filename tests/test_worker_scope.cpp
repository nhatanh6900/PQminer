// Only inspect the two short-lived sessions created by this test. No signals.
#include "pearl_workers_linux.h"
#include <cassert>
#include <sys/wait.h>

struct Session {
    pid_t pid;
    int close_fd;

    Session() {
        int ready[2], done[2];
        if (pipe(ready) || pipe(done) || (pid = fork()) < 0) std::abort();
        char c = 'R';
        if (!pid) {
            close(ready[0]);
            close(done[1]);
            if (setsid() == -1 || write(ready[1], &c, 1) != 1) _exit(2);
            close(ready[1]);
            if (read(done[0], &c, 1) != 0) _exit(3);
            _exit(0);
        }
        close(ready[1]);
        close(done[0]);
        if (read(ready[0], &c, 1) != 1) std::abort();
        close(ready[0]);
        close_fd = done[1];
    }

    ~Session() {
        close(close_fd);
        int status;
        if (waitpid(pid, &status, 0) != pid || status != 0) std::abort();
    }
};

int main() {
    Session a, b;
    unsetenv("PQMINER_PEARL_SID");
    assert(!PearlScope::for_child(-1).valid());
    setenv("PQMINER_PEARL_SID", "123oops", 1);
    assert(!PearlScope::for_child(-1).valid());
    setenv("PQMINER_PEARL_SID", std::to_string(a.pid).c_str(), 1);
    auto scope = PearlScope::for_child(-1);
    assert(scope.owns(a.pid) && !scope.owns(b.pid));
    assert(scope.workers("test-worker") == std::vector<pid_t>{a.pid});
    assert(scope.workers("unrelated").empty());
    assert(PearlScope::for_child(b.pid).workers("test-worker") == std::vector<pid_t>{b.pid});
    std::puts("PASS: two same-name processes in independent sessions");
}
