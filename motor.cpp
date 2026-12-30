// Pixel geometry and contact servo. Camera coordinates increase downwards.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>
using namespace std;
constexpr double pi = 3.141592653589793;
double clamp1(double x, double a, double b) { return max(a, min(x, b)); }
double wrap(double a) { return remainder(a, 2 * pi); }
struct V {
  double x = 0, y = 0;
  V operator+(V b) const { return {x + b.x, y + b.y}; }
  V operator-(V b) const { return {x - b.x, y - b.y}; }
  V operator*(double k) const { return {x * k, y * k}; }
  double dot(V b) const { return x * b.x + y * b.y; }
  double cross(V b) const { return x * b.y - y * b.x; }
  V ort() const { return {-y, x}; }
  double n2() const { return x * x + y * y; }
  double norm() const { return sqrt(n2()); }
  V cap(double k) const { return n2() > k * k ? *this * (k / norm()) : *this; }
};
struct Rot {
  double c, s;
  Rot(double a) : c(cos(a)), s(sin(a)) {}
  V apply(V v) const { return {c * v.x - s * v.y, s * v.x + c * v.y}; }
  V inv(V v) const { return {c * v.x + s * v.y, -s * v.x + c * v.y}; }
};
struct Pose {
  V p;
  double a;
};
struct Box {
  V p, h;
};
struct Contact {
  V q, n;
  double l;
};
struct Shape {
  vector<Box> boxes;
  vector<Contact> actions;
  V centroid;
  double I = 3000;
  double dist(V p) const {
    double d = 1e4;
    for (auto b : boxes)
      d = min(d, max(abs(p.x - b.p.x) - b.h.x, abs(p.y - b.p.y) - b.h.y));
    return d;
  }
  void init(const double *data, int size) {
    double area = 0;
    for (int i = 0; i < size; ++i) {
      Box b = {{data[4 * i], data[4 * i + 1]}, {data[4 * i + 2], data[4 * i + 3]}};
      boxes.push_back(b);
      double a = b.h.x * b.h.y;
      centroid = centroid + b.p * a;
      area += a;
    }
    centroid = centroid * (1 / area);
    for (auto b : boxes)
      for (V n : array<V, 4>{{{1, 0}, {-1, 0}, {0, 1}, {0, -1}}}) {
        V t = n.ort();
        double h = abs(b.h.dot(t));
        for (int i = 0; i <= int(h / 2); i++) {
          double offset = (2. * i / int(h / 2) - 1) * (h - 3);
          V q = b.p + t * offset - n * (abs(b.h.dot(n)) + 15);
          if (dist(q - n * 0.01) > 15 && dist(q - n * 3) > 17.9)
            actions.push_back({q, n, q.cross(n)});
        }
      }
  }
};
struct Controller {
  Shape shape;
  Pose goal, prev;
  bool initial = true;
  int time = 0;
  vector<V> edge;
  double error(Pose x) {
    double sum = 0;
    Rot r(x.a);
    for (V p : edge) {
      double d = shape.dist(r.inv(p - x.p));
      sum += min(d * d, 144.);
    }
    return sum / edge.size();
  }
  double confidence = 0;
  Pose see(const unsigned char *rgb, V agent) {
    bool fg[96][96];
    V center{};
    int n = 0;
    for (int y = 0; y < 96; y++)
      for (int x = 0; x < 96; x++) {
        auto p = rgb + 3 * (y * 96 + x);
        fg[y][x] = (abs(p[0] - 142) <= 5 && abs(p[1] - 163) <= 5 && abs(p[2] - 183) <= 5);
        if (fg[y][x]) {
          center = center + V{double(x), double(y)};
          n++;
        }
      }
    if (n < 24)
      return initial ? goal : prev;
    double h = 512. / 96;
    auto pt = [&](double x, double y) { return V{(x + .5) * h - .5, (y + .5) * h - .5}; };
    center = pt(center.x / n, center.y / n);
    edge.clear();
    for (int y = 1; y < 96; y++)
      for (int x = 1; x < 96; x++) {
        if (fg[y][x] != fg[y][x - 1]) {
          V p = pt(x - .5, y);
          if ((agent - p).n2() > 17 * 17)
            edge.push_back(p);
        }
        if (fg[y][x] != fg[y - 1][x]) {
          V p = pt(x, y - .5);
          if ((agent - p).n2() > 17 * 17)
            edge.push_back(p);
        }
      }
    if (edge.size() < 10)
      return initial ? goal : prev;
    Pose best = prev;
    double cost = 1e9;
    auto offer = [&](Pose x) {
      double e = error(x);
      if (e < cost) {
        cost = e;
        best = x;
      }
    };
    if (!initial)
      offer(prev);
    if (cost > 4) {
      for (int i = 0; i < 36; i++) {
        double a = i * pi / 18;
        offer({center - Rot(a).apply(shape.centroid), a});
      }
    }
    for (double step : {5., 2.5, 1.25, .55, .25}) {
      for (int it = 0; it < 3; it++) {
        Pose x = best;
        double before = cost;
        for (int sign : {-1, 1}) {
          offer({x.p + V{sign * step, 0}, x.a});
          offer({x.p + V{0, sign * step}, x.a});
          offer({x.p, x.a + sign * step / 48});
        }
        if (cost == before)
          break;
      }
    }
    confidence = cost;
    return best;
  }
  // Configuration space uses the radius of the pusher, plus a travel margin.
  bool clear(V a, V q, double g) const {
    for (auto b : shape.boxes) {
      V d = q - a, r = b.p - a;
      double lo = 0, hi = 1;
      auto clip = [&](double v, double w, double h) {
        if (abs(v) < 1e-8) {
          if (abs(w) >= h)
            hi = -1;
          return;
        }
        double t = w / v, z = h / abs(v);
        lo = max(lo, t - z);
        hi = min(hi, t + z);
      };
      clip(d.x, r.x, b.h.x + g);
      clip(d.y, r.y, b.h.y + g);
      if (hi > lo + 1e-6)
        return false;
    }
    return true;
  }
  V route(V a, V end, Pose pos) {
    double margin = 17.5;
    if (clear(a, end, margin))
      return end;
    vector<V> v{a, end};
    for (auto b : shape.boxes)
      for (int i : {-1, 1})
        for (int j : {-1, 1}) {
          V p = b.p + V{i * (b.h.x + 21), j * (b.h.y + 21)};
          V w = pos.p + Rot(pos.a).apply(p);
          w.x = clamp1(w.x, 2, 510);
          w.y = clamp1(w.y, 2, 510);
          p = Rot(pos.a).inv(w - pos.p);
          if (shape.dist(p) < margin)
            continue;
          v.push_back(p);
        }
    int m = v.size();
    vector<double> dist(m, 1e7);
    vector<int> parent(m, -1), done(m);
    dist[1] = 0;
    for (int i = 0; i < m; i++) {
      int u = -1;
      for (int j = 0; j < m; j++)
        if (!done[j] && (u < 0 || dist[j] < dist[u]))
          u = j;
      if (u < 0 || u == 0 || dist[u] >= 1e6)
        break;
      done[u] = 1;
      for (int j = 0; j < m; j++) {
        if (done[j])
          continue;
        double l = dist[u] + (v[u] - v[j]).norm();
        if (l < dist[j] && clear(v[u], v[j], margin))
          dist[j] = l, parent[j] = u;
      }
    }
    if (parent[0] >= 0)
      return v[parent[0]];
    // Retreat from contact before rounding a corner.
    V best = a;
    double cost = 1e9;
    for (int i = 0; i < 36; i++) {
      V x = a + Rot(i * pi / 18).apply({14, 0});
      V w = pos.p + Rot(pos.a).apply(x);
      double d = shape.dist(x);
      double c = 14 * max(0., 24. - d) + (x - end).norm() +
                 20 * max({0., 2 - w.x, 2 - w.y, w.x - 510, w.y - 510});
      if (c < cost)
        cost = c, best = x;
    }
    return best;
  }
  vector<V> ban;
  int chosen = -1, mode = 0, steps = 0, tries = 0;
  V velocity{};
  double merit = 0, gap = 0;
  V next(Pose pose, V agent) {
    Rot R(pose.a);
    V pos = R.inv(agent - pose.p), delta = R.inv(goal.p - pose.p);
    double da = wrap(goal.a - pose.a), r = 55, theta = r * da;
    double length = sqrt(delta.n2() + theta * theta);
    auto drive = [&](V move) {
      V u = agent + (R.apply(move) - velocity * .0299318125) * (1 / .295671786);
      u = {clamp1(u.x, 0, 512), clamp1(u.y, 0, 512)};
      velocity = (u - agent) * 3.74147656 - velocity * .006552332;
      return u;
    };
    auto score = [&](Contact c) {
      double k = r * c.l / shape.I;
      return (delta.dot(c.n) + theta * k) / sqrt(1 + k * k);
    };
    for (int rep = 0; rep < 2; rep++) {
      if (chosen < 0) {
        double value = -1e8;
        int i = 0;
        for (auto c : shape.actions) {
          V q = c.q - c.n * 7;
          V w = pose.p + R.apply(q);
          double cost = max({0., 2 - w.x, 2 - w.y, w.x - 510, w.y - 510});
          double potential = score(c) / max(.1, length) - .0010 * (q - pos).norm() - .04 * cost;
          for (V t : ban)
            potential -= max(0., 1. - (q - t).norm() / 38.);
          if (potential > value)
            value = potential, chosen = i;
          ++i;
        }
        steps = 0;
        mode = 1;
      }
      Contact c = shape.actions[chosen];
      steps++;
      merit = score(c);
      V q = c.q - c.n * 7;
      gap = (c.q - pos).dot(c.n);
      double lateral = abs((c.q - pos).cross(c.n));
      if (mode == 1) {
        if (lateral < 2.3 && gap < 10 && gap > -8)
          mode = 2;
        else if (steps < 24)
          return drive((route(pos, q, pose) - pos).cap(65));
        else {
          if (ban.size() >= 6)
            ban.erase(ban.begin());
          ban.push_back(q);
          chosen = -1;
          ++tries;
          continue;
        }
      }
      if (merit < length * .21 || lateral > 13 || gap > 18 || steps > 36) {
        chosen = -1;
        continue;
      }
      double k = r * c.l / shape.I;
      double advance = min(23., merit / sqrt(1 + k * k) * .97);
      double turn = advance * c.l / shape.I;
      V aim = c.n * advance + Rot(turn).apply(c.q) + c.n * .45;
      V move = aim - pos;
      return drive(move.cap(36));
    }
    return drive({});
  }
};
extern "C" Controller *create(const double *b, int size, double x, double y, double a) {
  auto *c = new Controller();
  c->shape.init(b, size);
  c->goal = {{x, y}, a};
  return c;
}
extern "C" void destroy(Controller *c) { delete c; }
extern "C" void act(Controller *c, const unsigned char *rgb, const double *o, double *out) {
  V agent{o[0], o[1]};
  Pose current = c->see(rgb, agent);
  V cmd = c->next(current, agent);
  c->initial = false;
  c->prev = current;
  c->time++;
  out[0] = cmd.x;
  out[1] = cmd.y;
  out[2] = current.p.x;
  out[3] = current.p.y;
  out[4] = current.a;
  out[5] = c->confidence;
  out[6] = c->chosen;
  out[7] = c->mode;
  out[8] = c->steps;
  out[9] = c->gap;
  out[10] = c->merit;
  out[11] = c->tries;
}
