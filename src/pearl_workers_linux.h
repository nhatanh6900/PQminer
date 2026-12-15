#pragma once

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <string>
#include <unistd.h>
#include <vector>

// The guard starts Pearl in its own session. A directly spawned --pearl-cmd
// instead owns a process group. Never infer ownership from a process name.
struct PearlScope {
    pid_t group;
    pid_t session;

    static PearlScope for_child(pid_t child) {
        if (child > 0) return {child, 0};
        const char *sid = std::getenv("PQMINER_PEARL_SID");
        if (!sid) return {};
        char *end = nullptr;
        long value = std::strtol(sid, &end, 10);
        if (*end || value <= 1 || value > INT_MAX) return {};
        return {0, static_cast<pid_t>(value)};
    }

    bool valid() const { return group > 0 || session > 0; }

    bool owns(pid_t pid) const {
        if (pid <= 1 || pid == getpid()) return false;
        return group > 0 ? getpgid(pid) == group : session > 0 && getsid(pid) == session;
    }

    std::vector<pid_t> workers(const std::string &name) const {
        std::vector<pid_t> children, leaders;
        if (!valid()) return {};
        DIR *dir = opendir("/proc");
        if (!dir) return {};
        while (auto *de = readdir(dir)) {
            if (de->d_name[0] < '0' || de->d_name[0] > '9') continue;
            pid_t pid = std::atoi(de->d_name);
            if (!owns(pid)) continue;
            char path[64], comm[64];
            std::snprintf(path, sizeof(path), "/proc/%d/comm", (int)pid);
            FILE *fp = std::fopen(path, "r");
            if (!fp) continue;
            bool ok = std::fgets(comm, sizeof(comm), fp) != nullptr;
            std::fclose(fp);
            if (!ok) continue;
            comm[std::strcspn(comm, "\n")] = '\0';
            if (name != comm) continue;
            if (pid == group || pid == session) leaders.push_back(pid);
            else children.push_back(pid);
        }
        closedir(dir);
        return children.empty() ? leaders : children;
    }
};
