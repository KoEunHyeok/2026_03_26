
from __future__ import annotations

from dataclasses import dataclass                           # 데이터 묶음 정의
from typing import List, Tuple, Dict, Optional, Iterable    # 타입 힌트
import math                                                 # 무한대, 수치 계산
from collections import defaultdict, deque                  # 그래프 인접리스트, queue처리


# ============================================================
# Paper-faithful reference implementation for
# Briskorn & Angeloudis (2016), Sections 4.2.1, 4.2.2 and 5
#
# Target setting:
#   - twin cranes
#   - predetermined container/job sequences
#   - detours allowed
#   - shortest path in obstacle graph / DAG
#
# What this file does:
#   1) builds both non-delay schedules
#   2) extracts lift/release operations
#   3) creates one twin-crane obstacle per conflicting pair of operations
#   4) builds the network described in Section 4.2.1
#   5) adds detour links from Section 4.2.2
#   6) solves the resulting DAG shortest path (Section 5)
#
# Important honesty note:
#   The paper leaves some implementation details implicit
#   (e.g. exact data structures / tie handling / border handling).
#   This file makes those choices explicit while staying as close
#   as possible to the paper's geometry and network rules.
# ============================================================


# -----------------------------
# Basic data model
# -----------------------------

EPS = 1e-9

# 문제
## 개별 작업 정보 (이름, origin, destination, lift & release시간)
@dataclass(frozen=True)
class Job:
    name: str
    origin: int     # oirigin row
    dest: int       # destination row
    lift: int       # pick up time
    release: int    # drop off time

## lift와 release 각각을 operation으로 정의
@dataclass(frozen=True)
class Operation:
    crane: int          # 1 or 2
    job_name: str
    kind: str           # "lift" or "release"
    row: int
    start: int          # first period index, 1-based as in paper
    end: int            # last period index, inclusive
    prev_row: Optional[int]
    next_row: Optional[int]

    @property
    def duration(self) -> int:
        return self.end - self.start + 1                ####### 1 왜 더하는지 확인 필요 #######

## 각 period마다 발생하는 이벤트 (lift, move, release)
@dataclass(frozen=True)
class Event:
    kind: str           # "move", "lift", "release"
    row_from: int
    row_to: int
    period: int
    row_during: Optional[int] = None


@dataclass(frozen=True)
class CraneSchedule:
    crane: int
    home_row: int
    events: Tuple[Event, ...]           # 크레인의 전체 event
    operations: Tuple[Operation, ...]   # 크레인의 전체 operation (lift or release)
    makespan: int


@dataclass(frozen=True)
class Obstacle:
    """
    Twin-crane obstacle.

    Geometry follows the 9-part obstacle described in Section 4.2.1.
    We use the octagon implied by:
      - central operation rectangle C
      - strips B, T, L, R
      - diagonal corner pieces BL, BR, TL, TR

    Parameters:
      row1, row2 : operation rows of cranes 1 and 2
      t11,t12    : operation interval for crane 1 (inclusive)
      t21,t22    : operation interval for crane 2 (inclusive)
      delta      : conflicting travel width = row1 - row2 + 1
    """
    op1_idx: int
    op2_idx: int
    row1: int
    row2: int
    t11: int
    t12: int
    t21: int
    t22: int
    delta: int

    @property
    def x1(self) -> int:
        return self.t11 - 1

    @property
    def x2(self) -> int:
        return self.t12

    @property
    def y1(self) -> int:
        return self.t21 - 1

    @property
    def y2(self) -> int:
        return self.t22

    # ---- key points used by Sections 4.2.1 and 4.2.2

    @property
    def B_ll(self) -> Tuple[float, float]:
        return (self.x1, self.y1 - self.delta)

    @property
    def B_lr(self) -> Tuple[float, float]:
        return (self.x2, self.y1 - self.delta)

    @property
    def T_ul(self) -> Tuple[float, float]:
        return (self.x1, self.y2 + self.delta)

    @property
    def T_ur(self) -> Tuple[float, float]:
        return (self.x2, self.y2 + self.delta)

    @property
    def L_ll(self) -> Tuple[float, float]:
        return (self.x1 - self.delta, self.y1)

    @property
    def L_ul(self) -> Tuple[float, float]:
        return (self.x1 - self.delta, self.y2)

    @property
    def R_lr(self) -> Tuple[float, float]:
        return (self.x2 + self.delta, self.y1)

    @property
    def R_ur(self) -> Tuple[float, float]:
        return (self.x2 + self.delta, self.y2)

    # obstacle형상 생성
    @property
    def octagon(self) -> Tuple[Tuple[float, float], ...]:
        # clockwise
        return (
            self.B_ll,
            self.B_lr,
            self.R_lr,
            self.R_ur,
            self.T_ur,
            self.T_ul,
            self.L_ul,
            self.L_ll,
        )

    def bottom_y(self) -> float:
        return self.y1 - self.delta

    def left_x(self) -> float:
        return self.x1 - self.delta


@dataclass(frozen=True)
class Edge:
    src: Tuple[float, float]
    dst: Tuple[float, float]
    weight: float
    diag_len: float
    hv_len: float
    detour_len: float
    label: str
    obstacle_pair: Optional[Tuple[int, int]] = None


# -----------------------------
# Schedule construction
# -----------------------------

## 각 크레인 별 non delay schedule
def build_non_delay_schedule(
    crane: int,                 # 어떤 크레인?
    jobs: List[Job],            # 할당된 작업 집합
    home_row: int,              # 초기 위치
    return_home: bool = True,   # 작업 끝나면 원위치로 돌아갈거냐 말거냐
) -> CraneSchedule:
    """
    Build the paper's non-delay schedule:
      - no waiting
      - no detours
      - move immediately toward the next required row
      - start operation immediately on arrival
    """
    events: List[Event] = []
    operations: List[Operation] = []

    cur_row = home_row
    period = 1

    op_rows: List[int] = []
    op_meta: List[Tuple[str, str, int, int, int]] = []  # job, kind, row, start, end

    ### 루프 하나 → job 하나 처리    
    for job in jobs:
        # move to origin
        step = 1 if job.origin > cur_row else -1    # 오른쪽으로 이동하냐, 왼쪽으로 이동하냐
        while cur_row != job.origin:
            nxt = cur_row + step
            events.append(Event("move", cur_row, nxt, period))
            cur_row = nxt
            period += 1

        # lift
        start = period
        for _ in range(job.lift):
            events.append(Event("lift", cur_row, cur_row, period, row_during=cur_row))
            period += 1     
        end = period - 1
        op_rows.append(job.origin)
        op_meta.append((job.name, "lift", job.origin, start, end))

        # move to destination
        step = 1 if job.dest > cur_row else -1
        while cur_row != job.dest:
            nxt = cur_row + step
            events.append(Event("move", cur_row, nxt, period))
            cur_row = nxt
            period += 1

        # release
        start = period
        for _ in range(job.release):
            events.append(Event("release", cur_row, cur_row, period, row_during=cur_row))
            period += 1
        end = period - 1
        op_rows.append(job.dest)
        op_meta.append((job.name, "release", job.dest, start, end))

    if return_home:
        step = 1 if home_row > cur_row else -1
        while cur_row != home_row:
            nxt = cur_row + step
            events.append(Event("move", cur_row, nxt, period))
            cur_row = nxt
            period += 1

    ## detour 조건 판단할 때 사용
    for k, (job_name, kind, row, start, end) in enumerate(op_meta):
        prev_row = op_meta[k - 1][2] if k > 0 else None
        next_row = op_meta[k + 1][2] if k + 1 < len(op_meta) else None
        operations.append(
            Operation(
                crane=crane,
                job_name=job_name,
                kind=kind,
                row=row,
                start=start,
                end=end,
                prev_row=prev_row,
                next_row=next_row,
            )
        )

    return CraneSchedule(
        crane=crane,
        home_row=home_row,
        events=tuple(events),
        operations=tuple(operations),
        makespan=period - 1,
    )


# -----------------------------
# Geometry helpers
# -----------------------------

## 두 벡터가 어느쪽으로 얼마나 기울었는지 회전방향을 알 수 있음 (양수면 반시계, 음수면 시계방향)
def _cross(ax: float, ay: float, bx: float, by: float) -> float:
    return ax * by - ay * bx


## 특정 좌표가 obstacle 내부에 있는지 판별 (내부에 있으면 True)
def point_in_polygon_strict(pt: Tuple[float, float], poly: Iterable[Tuple[float, float]]) -> bool:
    """
    Strict point-in-convex-polygon test.
    Border is NOT counted as interior.
    """
    x, y = pt
    verts = list(poly)      # obstacle 꼭짓점 리스트
    sign = None             # 방향 일관성 체크용
    n = len(verts)
    for i in range(n):
        x1, y1 = verts[i]
        x2, y2 = verts[(i + 1) % n]
        cp = _cross(x2 - x1, y2 - y1, x - x1, y - y1)
        if abs(cp) < EPS:
            return False
        cur = cp > 0
        if sign is None:
            sign = cur
        elif sign != cur:
            return False
    return True


def segment_intersection(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    q1: Tuple[float, float],
    q2: Tuple[float, float],
) -> Optional[Tuple[float, float, float, float]]:
    """
    Returns (x,y,t,u) if p(t)=q(u), 0<=t<=1, 0<=u<=1.
    Parallel/collinear cases are treated conservatively and skipped.
    """
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = q1
    x4, y4 = q2

    den = _cross(x2 - x1, y2 - y1, x4 - x3, y4 - y3)
    if abs(den) < EPS:
        return None

    t = _cross(x3 - x1, y3 - y1, x4 - x3, y4 - y3) / den
    u = _cross(x3 - x1, y3 - y1, x2 - x1, y2 - y1) / den

    if -EPS <= t <= 1 + EPS and -EPS <= u <= 1 + EPS:
        x = x1 + t * (x2 - x1)
        y = y1 + t * (y2 - y1)
        return (x, y, t, u)
    return None


def segment_crosses_obstacle_interior(
    a: Tuple[float, float],
    b: Tuple[float, float],
    obs: Obstacle,
) -> bool:
    """
    Conservative border-safe test:
    returns True iff open segment (a,b) enters obstacle interior.
    """
    if abs(a[0] - b[0]) < EPS and abs(a[1] - b[1]) < EPS:
        return False

    # sample midpoint first
    mx = 0.5 * (a[0] + b[0])
    my = 0.5 * (a[1] + b[1])
    if point_in_polygon_strict((mx, my), obs.octagon):
        return True

    # if segment intersects polygon boundary in more than endpoint-touch way,
    # test midpoints of induced subsegments
    ts = [0.0, 1.0]
    verts = list(obs.octagon)
    for i in range(len(verts)):
        q1 = verts[i]
        q2 = verts[(i + 1) % len(verts)]
        inter = segment_intersection(a, b, q1, q2)
        if inter is not None:
            _, _, t, _ = inter
            if EPS < t < 1 - EPS:
                ts.append(max(0.0, min(1.0, t)))
    ts = sorted(set(round(t, 12) for t in ts))
    for i in range(len(ts) - 1):
        tmid = 0.5 * (ts[i] + ts[i + 1])
        px = a[0] + tmid * (b[0] - a[0])
        py = a[1] + tmid * (b[1] - a[1])
        if point_in_polygon_strict((px, py), obs.octagon):
            return True
    return False


def segment_crosses_any_obstacle(
    a: Tuple[float, float],
    b: Tuple[float, float],
    obstacles: List[Obstacle],
    ignore: Optional[Obstacle] = None,
) -> bool:
    for obs in obstacles:
        if ignore is not None and obs == ignore:
            continue
        if segment_crosses_obstacle_interior(a, b, obs):
            return True
    return False


# -----------------------------
# Obstacles
# -----------------------------

def build_twin_obstacles(
    sched1: CraneSchedule,
    sched2: CraneSchedule,
) -> List[Obstacle]:
    """
    One obstacle per conflicting pair of operations:
      row1 > row2 - 1  <=> row1 >= row2
    """
    obstacles: List[Obstacle] = []

    for i, op1 in enumerate(sched1.operations):
        for j, op2 in enumerate(sched2.operations):
            if op1.row >= op2.row:
                delta = op1.row - op2.row + 1
                obstacles.append(
                    Obstacle(
                        op1_idx=i,
                        op2_idx=j,
                        row1=op1.row,
                        row2=op2.row,
                        t11=op1.start,
                        t12=op1.end,
                        t21=op2.start,
                        t22=op2.end,
                        delta=delta,
                    )
                )
    return obstacles


# -----------------------------
# Diagonal tracing
# -----------------------------

def first_diagonal_event(
    start: Tuple[float, float],
    C1: int,
    C2: int,
    obstacles: List[Obstacle],
) -> Tuple[str, Tuple[float, float], Optional[Obstacle]]:
    """
    Move from start along slope +1 diagonal until:
      - right/top boundary of outer rectangle, or
      - the first obstacle boundary encountered
    """
    s1, s2 = start
    max_step = min(C1 - s1, C2 - s2)

    best_t = max_step
    best_obs: Optional[Obstacle] = None
    best_pt = (s1 + max_step, s2 + max_step)
    best_kind = "boundary"

    ray_end = best_pt

    for obs in obstacles:
        verts = list(obs.octagon)
        for i in range(len(verts)):
            q1 = verts[i]
            q2 = verts[(i + 1) % len(verts)]
            inter = segment_intersection(start, ray_end, q1, q2)
            if inter is None:
                continue
            x, y, t, _ = inter
            if t < EPS:
                continue
            if t < best_t - EPS:
                best_t = t
                best_pt = (x, y)
                best_obs = obs
                best_kind = "obstacle"

    return best_kind, best_pt, best_obs


# -----------------------------
# Visibility / concealment wrt a diagonal
# -----------------------------

def visible_from_diagonal_to_bottom(
    start: Tuple[float, float],
    obs: Obstacle,
    obstacles: List[Obstacle],
    y_hit_limit: float,
) -> bool:
    s1, s2 = start
    yb = obs.bottom_y()

    if yb < s2 - EPS or yb > y_hit_limit + EPS:
        return False

    # point where the current diagonal reaches the obstacle's bottom y
    p = (s1 + (yb - s2), yb)
    q = obs.B_lr

    if q[0] < p[0] - EPS:
        return False

    return not segment_crosses_any_obstacle(p, q, obstacles, ignore=obs)


def visible_from_diagonal_to_left(
    start: Tuple[float, float],
    obs: Obstacle,
    obstacles: List[Obstacle],
    x_hit_limit: float,
) -> bool:
    s1, s2 = start
    xl = obs.left_x()

    if xl < s1 - EPS or xl > x_hit_limit + EPS:
        return False

    p = (xl, s2 + (xl - s1))
    q = obs.L_ul

    if q[1] < p[1] - EPS:
        return False

    return not segment_crosses_any_obstacle(p, q, obstacles, ignore=obs)


# -----------------------------
# Graph construction
# -----------------------------

class TwinPaperGraphBuilder:
    def __init__(
        self,
        sched1: CraneSchedule,
        sched2: CraneSchedule,
        obstacles: List[Obstacle],
    ) -> None:
        self.sched1 = sched1
        self.sched2 = sched2
        self.obstacles = obstacles
        self.C1 = sched1.makespan
        self.C2 = sched2.makespan
        self.start = (0.0, 0.0)
        self.finish = (float(self.C1), float(self.C2))

        self.nodes: set[Tuple[float, float]] = {self.start, self.finish}
        self.edges_from: Dict[Tuple[float, float], List[Edge]] = defaultdict(list)

    def add_edge(
        self,
        src: Tuple[float, float],
        dst: Tuple[float, float],
        diag_len: float,
        hv_len: float,
        detour_len: float,
        label: str,
        obstacle_pair: Optional[Tuple[int, int]] = None,
    ) -> None:
        if dst[0] < src[0] - EPS or dst[1] < src[1] - EPS:
            return
        self.nodes.add(src)
        self.nodes.add(dst)
        w = diag_len + hv_len + detour_len
        self.edges_from[src].append(
            Edge(src, dst, w, diag_len, hv_len, detour_len, label, obstacle_pair)
        )

    def build(self) -> None:
        """
        Sections 4.2.1 + 4.2.2:
          - recursively expand from diagonal starting points
          - add no-detour and detour edges
        """
        q = deque([self.start])
        seen = set()

        while q:
            s = q.popleft()
            if s in seen:
                continue
            seen.add(s)

            kind, hit_pt, hit_obs = first_diagonal_event(s, self.C1, self.C2, self.obstacles)
            diag_len = hit_pt[0] - s[0]

            if kind == "boundary":
                # Step 4: if top or right edge is reached then move along that edge to finish.
                hv_len = (self.finish[0] - hit_pt[0]) + (self.finish[1] - hit_pt[1])
                self.add_edge(
                    s, self.finish, diag_len=diag_len, hv_len=hv_len,
                    detour_len=0.0, label="diag_to_boundary_then_finish"
                )
                continue

            assert hit_obs is not None
            x_hit, y_hit = hit_pt

            # -------------------------
            # Section 4.2.1:
            #   bottom-border connections (right of diagonal)
            # -------------------------
            for obs in self.obstacles:
                if visible_from_diagonal_to_bottom(s, obs, self.obstacles, y_hit):
                    yb = obs.bottom_y()
                    p = (s[0] + (yb - s[1]), yb)       # point on current diagonal
                    dst = obs.B_lr                    # lower-right corner of part B
                    dlen = p[0] - s[0]
                    hv = dst[0] - p[0]
                    self.add_edge(
                        s, dst, diag_len=dlen, hv_len=hv, detour_len=0.0,
                        label="bottom_border",
                        obstacle_pair=(obs.op1_idx, obs.op2_idx),
                    )
                    q.append(dst)

            # -------------------------
            # Section 4.2.1:
            #   left-border connections (above diagonal)
            # -------------------------
            for obs in self.obstacles:
                if visible_from_diagonal_to_left(s, obs, self.obstacles, x_hit):
                    xl = obs.left_x()
                    p = (xl, s[1] + (xl - s[0]))      # point on current diagonal
                    dst = obs.L_ul                    # upper-left corner of part L
                    dlen = p[0] - s[0]
                    hv = dst[1] - p[1]
                    self.add_edge(
                        s, dst, diag_len=dlen, hv_len=hv, detour_len=0.0,
                        label="left_border",
                        obstacle_pair=(obs.op1_idx, obs.op2_idx),
                    )
                    q.append(dst)

            # -------------------------
            # Section 4.2.2:
            # detour extensions
            # -------------------------
            for obs in self.obstacles:
                op1 = self.sched1.operations[obs.op1_idx]
                op2 = self.sched2.operations[obs.op2_idx]

                # 1) If a path passes below the lower right corner of part B ...
                if visible_from_diagonal_to_bottom(s, obs, self.obstacles, y_hit):
                    b_lr = obs.B_lr
                    t_ur = obs.T_ur
                    b_ll = obs.B_ll
                    t_ul = obs.T_ul

                    # next operation of crane 1
                    if op1.next_row is not None and op1.next_row >= op1.row:
                        yb = obs.bottom_y()
                        p = (s[0] + (yb - s[1]), yb)
                        dlen = p[0] - s[0]
                        det = t_ur[1] - b_lr[1]
                        self.add_edge(
                            s, t_ur, diag_len=dlen, hv_len=0.0, detour_len=det,
                            label="detour_c1_below_lr_to_Tur",
                            obstacle_pair=(obs.op1_idx, obs.op2_idx),
                        )
                        q.append(t_ur)

                    # 2) If a path passes below the lower left corner of part B ...
                    if op1.prev_row is not None and op1.prev_row >= op1.row:
                        yb = obs.bottom_y()
                        p = (s[0] + (yb - s[1]), yb)
                        dlen = p[0] - s[0]
                        det = t_ul[1] - b_ll[1]
                        self.add_edge(
                            s, t_ul, diag_len=dlen, hv_len=0.0, detour_len=det,
                            label="detour_c1_below_ll_to_Tul",
                            obstacle_pair=(obs.op1_idx, obs.op2_idx),
                        )
                        q.append(t_ul)

                # 3) If a path passes left of the upper left corner of part L ...
                if visible_from_diagonal_to_left(s, obs, self.obstacles, x_hit):
                    l_ul = obs.L_ul
                    r_ur = obs.R_ur
                    l_ll = obs.L_ll
                    r_lr = obs.R_lr

                    if op2.next_row is not None and op2.next_row <= op2.row:
                        xl = obs.left_x()
                        p = (xl, s[1] + (xl - s[0]))
                        dlen = p[0] - s[0]
                        det = r_ur[0] - l_ul[0]
                        self.add_edge(
                            s, r_ur, diag_len=dlen, hv_len=0.0, detour_len=det,
                            label="detour_c2_left_ul_to_Rur",
                            obstacle_pair=(obs.op1_idx, obs.op2_idx),
                        )
                        q.append(r_ur)

                    # 4) If a path passes left of the lower left corner of part L ...
                    if op2.prev_row is not None and op2.prev_row >= op2.row:
                        xl = obs.left_x()
                        p = (xl, s[1] + (xl - s[0]))
                        dlen = p[0] - s[0]
                        det = r_lr[0] - l_ll[0]
                        self.add_edge(
                            s, r_lr, diag_len=dlen, hv_len=0.0, detour_len=det,
                            label="detour_c2_left_ll_to_Rlr",
                            obstacle_pair=(obs.op1_idx, obs.op2_idx),
                        )
                        q.append(r_lr)

        # deduplicate exact duplicate edges, keeping minimum weight
        for src, eds in list(self.edges_from.items()):
            best: Dict[Tuple[Tuple[float, float], str], Edge] = {}
            for e in eds:
                key = (e.dst, e.label)
                if key not in best or e.weight < best[key].weight - EPS:
                    best[key] = e
            self.edges_from[src] = list(best.values())


# -----------------------------
# DAG shortest path (Section 5)
# -----------------------------

def shortest_path_dag(
    nodes: Iterable[Tuple[float, float]],
    edges_from: Dict[Tuple[float, float], List[Edge]],
    start: Tuple[float, float],
    finish: Tuple[float, float],
) -> Tuple[float, List[Edge]]:
    order = sorted(nodes, key=lambda p: (p[0] + p[1], p[0], p[1]))
    dist: Dict[Tuple[float, float], float] = {v: math.inf for v in order}
    pred: Dict[Tuple[float, float], Optional[Edge]] = {v: None for v in order}
    dist[start] = 0.0

    for u in order:
        if dist[u] == math.inf:
            continue
        for e in edges_from.get(u, []):
            v = e.dst
            nd = dist[u] + e.weight
            if nd + EPS < dist[v]:
                dist[v] = nd
                pred[v] = e

    if dist[finish] == math.inf:
        raise RuntimeError("No path from start to finish in constructed DAG.")

    path: List[Edge] = []
    cur = finish
    while cur != start:
        e = pred[cur]
        if e is None:
            raise RuntimeError("Broken predecessor chain.")
        path.append(e)
        cur = e.src
    path.reverse()
    return dist[finish], path


# -----------------------------
# High-level solver
# -----------------------------

@dataclass
class TwinPaperResult:
    schedule1: CraneSchedule
    schedule2: CraneSchedule
    obstacles: List[Obstacle]
    graph_nodes: List[Tuple[float, float]]
    graph_edges: List[Edge]
    best_path: List[Edge]
    best_length: float


def solve_twin_cranes_paper_exact_graph(
    jobs1: List[Job],
    jobs2: List[Job],
    home1: int,
    home2: int,
    return_home: bool = True,
) -> TwinPaperResult:
    """
    Paper-style workflow (Section 5):
      - construct non-delay schedules
      - identify conflicts / create obstacles
      - create graph G
      - shortest path in G
    """
    sched1 = build_non_delay_schedule(1, jobs1, home1, return_home=return_home)
    sched2 = build_non_delay_schedule(2, jobs2, home2, return_home=return_home)
    obstacles = build_twin_obstacles(sched1, sched2)

    builder = TwinPaperGraphBuilder(sched1, sched2, obstacles)
    builder.build()

    nodes = sorted(builder.nodes)
    edges = [e for u in builder.edges_from for e in builder.edges_from[u]]

    best_length, best_path = shortest_path_dag(
        nodes=nodes,
        edges_from=builder.edges_from,
        start=builder.start,
        finish=builder.finish,
    )

    return TwinPaperResult(
        schedule1=sched1,
        schedule2=sched2,
        obstacles=obstacles,
        graph_nodes=nodes,
        graph_edges=edges,
        best_path=best_path,
        best_length=best_length,
    )


# -----------------------------
# Pretty printing
# -----------------------------

def print_non_delay_schedule(s: CraneSchedule) -> None:
    print(f"Crane {s.crane} non-delay makespan C{s.crane} = {s.makespan}")
    for op in s.operations:
        print(
            f"  op[{op.kind}] job={op.job_name:>4} row={op.row:>2} "
            f"periods={op.start}-{op.end} prev={op.prev_row} next={op.next_row}"
        )


def print_obstacles(obstacles: List[Obstacle]) -> None:
    print(f"Number of obstacles = {len(obstacles)}")
    for k, o in enumerate(obstacles):
        print(
            f"  obs[{k:>2}] op1={o.op1_idx:>2} row1={o.row1:>2} "
            f"op2={o.op2_idx:>2} row2={o.row2:>2} "
            f"t11..t12={o.t11}-{o.t12}  t21..t22={o.t21}-{o.t22} "
            f"delta={o.delta}"
        )


def print_best_path(res: TwinPaperResult) -> None:
    print(f"Shortest path length / makespan = {res.best_length}")
    print("-" * 90)
    for i, e in enumerate(res.best_path):
        print(
            f"{i:>2}: {e.label:<28} "
            f"{e.src} -> {e.dst} | "
            f"w={e.weight:.3f} "
            f"(diag={e.diag_len:.3f}, hv={e.hv_len:.3f}, detour={e.detour_len:.3f}) "
            f"obs={e.obstacle_pair}"
        )


# -----------------------------
# Example
# -----------------------------

if __name__ == "__main__":
    # A small example.
    # Replace with your real instance.

    jobs1 = [
        Job("A", origin=0, dest=4, lift=1, release=1),
        Job("B", origin=2, dest=5, lift=1, release=1),
        Job("C", origin=4, dest=0, lift=1, release=1),
        Job("D", origin=5, dest=3, lift=1, release=1),
    ]
    jobs2 = [
        Job("E", origin=7, dest=2, lift=1, release=1),
        Job("F", origin=7, dest=1, lift=1, release=1),
        Job("G", origin=7, dest=3, lift=1, release=1),
        Job("H", origin=7, dest=3, lift=1, release=1),
    ]

    # Twin-crane interpretation in the paper:
    # crane 1 serves from row 0 side, crane 2 from row R+1 side.
    # Here we simply set homes explicitly.
    res = solve_twin_cranes_paper_exact_graph(
        jobs1=jobs1,
        jobs2=jobs2,
        home1=0,
        home2=7,
        return_home=True,
    )

    print_non_delay_schedule(res.schedule1)
    print_non_delay_schedule(res.schedule2)
    print("-" * 90)
    print_obstacles(res.obstacles)
    print("-" * 90)
    print(f"|V| = {len(res.graph_nodes)}")
    print(f"|E| = {len(res.graph_edges)}")
    print("-" * 90)
    print_best_path(res)
