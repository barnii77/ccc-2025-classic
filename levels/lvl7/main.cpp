#include <bits/stdc++.h>
using namespace std;

// ----- Pace model -----

static const vector<int> PACELIST = {-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5};
static unordered_map<int, int> P_TO_IDX;

// adjacency per axis: 1 accel/decel step
static unordered_map<int, vector<int>> ADJ;

void add_edge(int a, int b) {
    auto &va = ADJ[a];
    if (find(va.begin(), va.end(), b) == va.end()) va.push_back(b);
    auto &vb = ADJ[b];
    if (find(vb.begin(), vb.end(), a) == vb.end()) vb.push_back(a);
}

void init_pace_model() {
    for (size_t i = 0; i < PACELIST.size(); ++i) {
        P_TO_IDX[PACELIST[i]] = (int)i;
        ADJ[PACELIST[i]] = {PACELIST[i]};
    }
    // -1 ⇆ -2 ⇆ -3 ⇆ -4 ⇆ -5 ⇆ 0 ⇄ 5 ⇄ 4 ⇄ 3 ⇄ 2 ⇄ 1
    add_edge(0, 5);
    add_edge(0, -5);
    add_edge(5, 4);
    add_edge(4, 3);
    add_edge(3, 2);
    add_edge(2, 1);
    add_edge(-5, -4);
    add_edge(-4, -3);
    add_edge(-3, -2);
    add_edge(-2, -1);
}

// ----- Helpers -----

inline int sign(int v) {
    return (v > 0) - (v < 0);
}

inline int pace_duration(int p) {
    return (p == 0) ? 1 : std::abs(p);
}

struct PairHash {
    size_t operator()(const pair<int,int>& p) const noexcept {
        return (static_cast<size_t>(p.first) * 1315423911u) ^ static_cast<size_t>(p.second);
    }
};

unordered_set<pair<int,int>, PairHash> build_forbidden_cells(const vector<pair<int,int>>& asteroids) {
    unordered_set<pair<int,int>, PairHash> forbidden;
    forbidden.reserve(asteroids.size() * 25 * 2);
    for (auto &a : asteroids) {
        int ax = a.first, ay = a.second;
        for (int dx = -2; dx <= 2; ++dx) {
            for (int dy = -2; dy <= 2; ++dy) {
                forbidden.emplace(ax + dx, ay + dy);
            }
        }
    }
    return forbidden;
}

inline int heuristic(int x, int y, int tx, int ty) {
    return std::max(std::abs(tx - x), std::abs(ty - y));
}

// make A* more greedy: weight the heuristic more strongly
constexpr long long GREEDY_WEIGHT = 30;  // tweak this (2..5) for more/less greediness

// ----- Heavy validator for 2D path (micro-tick semantics) -----

bool validate_solution(
    const vector<int>& x_seq,
    const vector<int>& y_seq,
    int target_x, int target_y,
    const vector<pair<int,int>>& asteroids,
    int time_limit,
    vector<string>& problems
) {
    problems.clear();

    if (x_seq.empty()) {
        problems.push_back("X sequence must be non-empty.");
        return false;
    }
    if (y_seq.empty()) {
        problems.push_back("Y sequence must be non-empty.");
        return false;
    }

    if (x_seq[0] != 0) {
        problems.push_back("First X pace must be 0, got " + to_string(x_seq[0]) + ".");
    }
    if (y_seq[0] != 0) {
        problems.push_back("First Y pace must be 0, got " + to_string(y_seq[0]) + ".");
    }

    for (size_t i = 0; i < x_seq.size(); ++i) {
        if (!P_TO_IDX.count(x_seq[i])) {
            problems.push_back("X sequence: illegal pace " + to_string(x_seq[i]) +
                               " at index " + to_string(i) + ".");
        }
    }
    for (size_t i = 0; i < y_seq.size(); ++i) {
        if (!P_TO_IDX.count(y_seq[i])) {
            problems.push_back("Y sequence: illegal pace " + to_string(y_seq[i]) +
                               " at index " + to_string(i) + ".");
        }
    }

    auto forbidden = build_forbidden_cells(asteroids);

    int x = 0, y = 0;
    int t = 0;

    if (forbidden.count({x, y})) {
        problems.push_back("Start position (0,0) is inside an asteroid 5x5 block.");
    }

    size_t idx_x = 1;
    int px = x_seq[0];
    int rx = pace_duration(px);

    size_t idx_y = 1;
    int py = y_seq[0];
    int ry = pace_duration(py);

    auto success_condition = [&]() -> bool {
        if (x != target_x || y != target_y) return false;
        if (px != 0 || py != 0) return false;
        for (size_t i = idx_x; i < x_seq.size(); ++i)
            if (x_seq[i] != 0) return false;
        for (size_t i = idx_y; i < y_seq.size(); ++i)
            if (y_seq[i] != 0) return false;
        return true;
    };

    if (success_condition()) {
        if (t > time_limit) {
            problems.push_back("Reached target but time " + to_string(t) +
                               " exceeds limit " + to_string(time_limit) + ".");
        }
        return problems.empty();
    }

    while (t < time_limit) {
        ++t;

        --rx;
        --ry;

        if (rx == 0) {
            if (px != 0) x += sign(px);
            int new_px;
            if (idx_x < x_seq.size()) {
                new_px = x_seq[idx_x++];
            } else {
                new_px = 0;
            }
            auto &adj = ADJ[px];
            if (find(adj.begin(), adj.end(), new_px) == adj.end()) {
                problems.push_back("X accel/decel invalid: " +
                                   to_string(px) + " -> " + to_string(new_px) +
                                   " at time " + to_string(t) + ".");
            }
            px = new_px;
            rx = pace_duration(px);
        }

        if (ry == 0) {
            if (py != 0) y += sign(py);
            int new_py;
            if (idx_y < y_seq.size()) {
                new_py = y_seq[idx_y++];
            } else {
                new_py = 0;
            }
            auto &adj = ADJ[py];
            if (find(adj.begin(), adj.end(), new_py) == adj.end()) {
                problems.push_back("Y accel/decel invalid: " +
                                   to_string(py) + " -> " + to_string(new_py) +
                                   " at time " + to_string(t) + ".");
            }
            py = new_py;
            ry = pace_duration(py);
        }

        if (forbidden.count({x, y})) {
            problems.push_back("Collision at time " + to_string(t) +
                               " at position (" + to_string(x) + "," + to_string(y) +
                               ") inside asteroid 5x5 block.");
        }

        if (success_condition()) break;
    }

    if (!success_condition()) {
        problems.push_back("Did not reach target (" +
                           to_string(target_x) + "," + to_string(target_y) +
                           ") with both paces 0 within time " +
                           to_string(time_limit) + ".");
    }

    return problems.empty();
}

// ----- A* solver -----

struct State {
    int x, y, px, rx, py, ry;
    bool operator==(const State& o) const noexcept {
        return x==o.x && y==o.y && px==o.px && rx==o.rx && py==o.py && ry==o.ry;
    }
};

struct StateHash {
    size_t operator()(const State& s) const noexcept {
        size_t h = 0;
        auto mix = [&](int v) {
            h ^= std::hash<int>()(v) + 0x9e3779b9 + (h<<6) + (h>>2);
        };
        mix(s.x); mix(s.y); mix(s.px); mix(s.rx); mix(s.py); mix(s.ry);
        return h;
    }
};

struct Node {
    long long f;
    long long g;
    State s;
};

struct NodeCmp {
    bool operator()(const Node& a, const Node& b) const {
        return a.f > b.f; // min-heap
    }
};

pair<vector<int>, vector<int>> solve_case(
    int target_x, int target_y,
    const vector<pair<int,int>>& asteroids,
    int time_limit
) {
    auto forbidden = build_forbidden_cells(asteroids);

    if (forbidden.count({0,0})) {
        throw runtime_error("Start position is inside an asteroid block.");
    }

    int max_coord = time_limit;

    State start{0,0,0,1,0,1};
    const long long INF = (long long)4e18;

    unordered_map<State, long long, StateHash> g_cost;
    unordered_map<State, State, StateHash> parent;
    g_cost.reserve(100000);
    parent.reserve(100000);

    g_cost[start] = 0;
    parent[start] = State{0,0,0,0,0,0}; // dummy

    priority_queue<Node, vector<Node>, NodeCmp> heap;

    // Use weighted heuristic here (more greedy)
    long long h0 = GREEDY_WEIGHT * heuristic(0,0,target_x,target_y);
    heap.push(Node{h0, 0, start});

    bool have_goal = false;
    State goal;

    while (!heap.empty()) {
        Node cur = heap.top();
        heap.pop();
        const State &st = cur.s;
        long long g = cur.g;

        auto itg = g_cost.find(st);
        if (itg == g_cost.end() || g != itg->second) continue;

        if (st.x == target_x && st.y == target_y && st.px == 0 && st.py == 0) {
            have_goal = true;
            goal = st;
            break;
        }

        if (g >= time_limit) continue;

        int rx1 = st.rx - 1;
        int ry1 = st.ry - 1;

        int new_x = st.x;
        int new_y = st.y;

        if (rx1 == 0 && st.px != 0) new_x += sign(st.px);
        if (ry1 == 0 && st.py != 0) new_y += sign(st.py);

        if (std::abs(new_x) > max_coord || std::abs(new_y) > max_coord)
            continue;

        if (forbidden.count({new_x, new_y}))
            continue;

        vector<pair<int,int>> next_x_options;
        vector<pair<int,int>> next_y_options;

        if (rx1 > 0) {
            next_x_options.emplace_back(st.px, rx1);
        } else {
            const auto &adj = ADJ[st.px];
            for (int px2 : adj) {
                int rx2 = pace_duration(px2);
                next_x_options.emplace_back(px2, rx2);
            }
        }

        if (ry1 > 0) {
            next_y_options.emplace_back(st.py, ry1);
        } else {
            const auto &adj = ADJ[st.py];
            for (int py2 : adj) {
                int ry2 = pace_duration(py2);
                next_y_options.emplace_back(py2, ry2);
            }
        }

        for (auto &nx : next_x_options) {
            for (auto &ny : next_y_options) {
                State ns{new_x, new_y, nx.first, nx.second, ny.first, ny.second};
                long long g2 = g + 1;
                if (g2 > time_limit) continue;

                auto it_prev = g_cost.find(ns);
                long long prev_best = (it_prev == g_cost.end()) ? INF : it_prev->second;
                if (g2 < prev_best) {
                    g_cost[ns] = g2;
                    parent[ns] = st;
                    long long h2 = GREEDY_WEIGHT * heuristic(new_x, new_y, target_x, target_y);
                    heap.push(Node{g2 + h2, g2, ns});
                }
            }
        }
    }

    if (!have_goal) {
        auto [ax0, ay0] = asteroids.empty() ? make_pair(0,0) : asteroids[0];
        throw runtime_error(
            "No path found to target=(" + to_string(target_x) + "," + to_string(target_y) +
            ") within time " + to_string(time_limit) +
            " (first asteroid at " + to_string(ax0) + "," + to_string(ay0) + ")"
        );
    }

    vector<State> path_states;
    {
        State cur = goal;
        while (true) {
            path_states.push_back(cur);
            auto itp = parent.find(cur);
            if (itp == parent.end()) break;
            State p = itp->second;
            if (p.x==0 && p.y==0 && p.px==0 && p.rx==1 && p.py==0 && p.ry==1) {
                path_states.push_back(p);
                break;
            }
            cur = p;
        }
        reverse(path_states.begin(), path_states.end());
    }

    if (path_states.empty()) {
        throw runtime_error("Internal error: empty path_states.");
    }

    vector<int> x_seq;
    vector<int> y_seq;
    x_seq.push_back(path_states[0].px);
    y_seq.push_back(path_states[0].py);

    for (size_t i = 1; i < path_states.size(); ++i) {
        const State &prev = path_states[i-1];
        const State &cur = path_states[i];

        if (prev.rx == 1) {
            x_seq.push_back(cur.px);
        }
        if (prev.ry == 1) {
            y_seq.push_back(cur.py);
        }
    }

    vector<string> problems;
    if (!validate_solution(x_seq, y_seq, target_x, target_y, asteroids, time_limit, problems)) {
        cerr << "[WARNING] Invalid solution detected by validator "
             << "for target=(" << target_x << "," << target_y << ")"
             << " with first asteroid at (" << asteroids[0].first
             << "," << asteroids[0].second << "):\n";
        for (auto &msg : problems) {
            cerr << "  - " << msg << "\n";
        }
        cerr.flush();
    }

    return {x_seq, y_seq};
}

// ----- Parallel driver with file I/O (input.txt -> output.txt) -----

struct CaseInput {
    int idx;
    int target_x, target_y;
    int time_limit;
    vector<pair<int,int>> asteroids;
};

struct CaseOutput {
    vector<int> x_seq;
    vector<int> y_seq;
    int target_x, target_y;
    vector<pair<int,int>> asteroids;
};

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    init_pace_model();

    ifstream fin("input.txt");
    if (!fin) {
        cerr << "Failed to open input.txt\n";
        return 1;
    }

    int n;
    if (!(fin >> n)) {
        return 0;
    }

    vector<CaseInput> cases;
    cases.reserve(n);

    for (int case_idx = 1; case_idx <= n; ++case_idx) {
        string targetPart;
        int time_limit;
        fin >> targetPart >> time_limit; // "tx,ty" and T
        int comma_pos = targetPart.find(',');
        int target_x = stoi(targetPart.substr(0, comma_pos));
        int target_y = stoi(targetPart.substr(comma_pos + 1));

        int A;
        fin >> A;

        vector<pair<int,int>> asteroids;
        asteroids.reserve(A);
        for (int i = 0; i < A; ++i) {
            string part;
            fin >> part; // "ax,ay"
            int cpos = part.find(',');
            int ax = stoi(part.substr(0, cpos));
            int ay = stoi(part.substr(cpos + 1));
            asteroids.emplace_back(ax, ay);
        }

        cases.push_back(CaseInput{case_idx, target_x, target_y, time_limit, asteroids});
    }

    fin.close();

    int hw = (int)std::thread::hardware_concurrency();
    if (hw <= 0) hw = 1;
    int workers = max(1, (hw * 3) / 4);

    cerr << "[A*] Using " << workers << " worker threads out of "
         << hw << " hardware cores.\n";
    cerr.flush();

    vector<CaseOutput> outputs(cases.size() + 1); // 1-based by idx
    atomic<int> completed(0);

    auto start_time = chrono::steady_clock::now();
    mutex log_mutex;

    atomic<size_t> next_index(0);

    auto worker_fn = [&]() {
        while (true) {
            size_t idx = next_index.fetch_add(1);
            if (idx >= cases.size()) break;

            const CaseInput &ci = cases[idx];

            auto res = solve_case(ci.target_x, ci.target_y, ci.asteroids, ci.time_limit);

            CaseOutput co;
            co.x_seq = std::move(res.first);
            co.y_seq = std::move(res.second);
            co.target_x = ci.target_x;
            co.target_y = ci.target_y;
            co.asteroids = ci.asteroids;
            outputs[ci.idx] = std::move(co);

            int done = ++completed;
            double elapsed =
                chrono::duration<double>(chrono::steady_clock::now() - start_time).count();
            double avg_per_case = elapsed / done;
            double remaining = avg_per_case * (cases.size() - done);

            {
                lock_guard<mutex> lk(log_mutex);
                cerr << "[A*] Completed " << done << "/" << cases.size()
                     << " cases (case " << ci.idx << ": (" << ci.target_x
                     << "," << ci.target_y << "), " << ci.asteroids.size()
                     << " asteroids), elapsed " << fixed << setprecision(1)
                     << elapsed << "s, ETA " << remaining << "s\n";
                cerr.flush();
            }
        }
    };

    vector<thread> threads;
    threads.reserve(workers);
    for (int i = 0; i < workers; ++i) {
        threads.emplace_back(worker_fn);
    }
    for (auto &th : threads) th.join();

    ofstream fout("output.txt");
    if (!fout) {
        cerr << "Failed to open output.txt for writing\n";
        return 1;
    }

    for (int case_idx = 1; case_idx <= n; ++case_idx) {
        const CaseOutput &co = outputs[case_idx];
        for (size_t i = 0; i < co.x_seq.size(); ++i) {
            if (i) fout << ' ';
            fout << co.x_seq[i];
        }
        fout << "\n";
        for (size_t i = 0; i < co.y_seq.size(); ++i) {
            if (i) fout << ' ';
            fout << co.y_seq[i];
        }
        fout << "\n";
    }

    fout.close();
    return 0;
}
