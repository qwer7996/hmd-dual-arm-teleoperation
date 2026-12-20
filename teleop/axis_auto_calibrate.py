#!/usr/bin/env python3
"""
axis_auto_calibrate.py
=========================================================
UE5 ↔ 로봇 축 매핑(AXIS_L / AXIS_R) 자동 보정 스크립트
=========================================================
[목적]
  UE5를 재설정하거나 바디트래킹 리그가 바뀌어 VR이 보내는 본 회전값의
  '의미'(어떤 변수가 어떤 물리 동작에 대응하는지)가 달라졌을 때,
  AXIS_L / AXIS_R 매핑을 손으로 추측해서 고치는 대신
  실측 데이터를 바탕으로 자동으로 다시 산출합니다.

[안전성 — 중요]
  이 스크립트는 Dynamixel SDK를 import하지 않고, 모터에 어떠한 쓰기(write)
  명령도 보내지 않습니다. UDP 수신 + 소프트웨어 연산만 수행하므로
  하드웨어 충돌/오동작 위험이 전혀 없습니다. (--no-robot 모드와 동일한 안전 수준)

[원리]
  1단계 (변수 식별, 완전 자동)
    조인트별로 "이 동작을 해주세요" 안내 → 정지-동작-유지-복귀 구간 동안
    s_roll / s_pitch / s_yaw / elbow / w_pitch / w_yaw 6개 변수의 변화폭을 측정.
    이미 다른 조인트에 배정되지 않은 변수 중 변화폭이 가장 큰 변수를 배정.

  2단계 (부호 확인, 질문 1개로 결정)
    "이 동작을 할 때 로봇이 Min 방향과 Max 방향 중 어디로 가야 합니까?"
    라는 질문(JOINT_LIMITS 측정 당시 이미 정해둔 기구적 정의)에 답하면,
    실측된 변수 변화 부호와 조합해 AXIS sign(+1/-1)을 자동 계산.
    → 모터를 실제로 움직이지 않고도 안전하게 부호 결정 가능.

[실행]
  python3 axis_auto_calibrate.py --host 0.0.0.0 --port 5000
  python3 axis_auto_calibrate.py --side R          # 오른팔만 보정
  python3 axis_auto_calibrate.py --side L          # 왼팔만 보정

[출력]
  axis_mapping_YYYYMMDD_HHMMSS.json  (AXIS_L / AXIS_R 결과)
  메인 제어 스크립트 연동 방법은 콘솔 안내 메시지 참고
"""

import sys, os, time, math, socket, json, argparse, datetime, glob
import numpy as np

# ════════════════════════════════════════════════════════════════════════════
#  [1] 설정값 — 메인 제어 스크립트(vr_dual_arm_control2_pp.py)와 동일하게 유지
# ════════════════════════════════════════════════════════════════════════════
DEFAULT_UDP_IP   = "0.0.0.0"
DEFAULT_UDP_PORT = 5000

BONE_NAMES = {
    'L': {'upper': 'L_UpperArm', 'lower': 'L_LowerArm', 'wrist': 'L_WristTwist'},
    'R': {'upper': 'R_UpperArm', 'lower': 'R_LowerArm', 'wrist': 'R_WristTwist'},
}

# 조인트별 안내 동작 (메인 스크립트의 J1~J6 정의와 동일한 순서/의미)
SEQUENCE = [
    ('J1', '어깨를 옆으로 벌리기 (측면으로 들어올리기)'),
    ('J2', '어깨를 앞으로 들어올리기'),
    ('J3', '팔꿈치를 굽혔다 펴기'),
    ('J4', '팔뚝(어깨)을 안쪽/바깥쪽으로 비틀기'),
    ('J5', '손목을 위아래로 까딱이기'),
    ('J6', '손목을 좌우로 비틀기 (트위스트)'),
]

VARS = ['s_roll', 's_pitch', 's_yaw', 'elbow', 'w_pitch', 'w_yaw']

BASELINE_SEC = 1.5
ACTIVE_SEC   = 2.5
HOLD_SEC     = 1.5
RETURN_SEC   = 1.0

SPIKE_THRESH_DEG = 90.0  # extract_euler 스파이크 필터 — 메인 스크립트와 동일

C_END="\033[0m"; C_BOLD="\033[1m"; C_RED="\033[91m"; C_GREEN="\033[92m"
C_YELLOW="\033[93m"; C_CYAN="\033[96m"


# ════════════════════════════════════════════════════════════════════════════
#  [2] VR 추출 함수 — 메인 스크립트와 동일 로직 (독립 실행을 위해 복제)
# ════════════════════════════════════════════════════════════════════════════
def quat_to_mat(x, y, z, w):
    xx, yy, zz = x*x, y*y, z*z
    xy, xz, yz, xw, yw, zw = x*y, x*z, y*z, x*w, y*w, z*w
    return np.array([
        [1-2*(yy+zz), 2*(xy-zw),  2*(xz+yw)],
        [2*(xy+zw),   1-2*(xx+zz),2*(yz-xw)],
        [2*(xz-yw),   2*(yz+xw),  1-2*(xx+yy)],
    ])

def mat_to_euler(R):
    sy = math.sqrt(R[0,0]**2 + R[1,0]**2)
    if sy >= 1e-6:
        return (math.degrees(math.atan2(R[2,1], R[2,2])),
                math.degrees(math.atan2(-R[2,0], sy)),
                math.degrees(math.atan2(R[1,0], R[0,0])))
    else:
        return (math.degrees(math.atan2(-R[1,2], R[1,1])),
                math.degrees(math.atan2(-R[2,0], sy)), 0.0)

def vec_angle(v1, v2):
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6: return 0.0
    return math.degrees(math.acos(np.clip(np.dot(v1/n1, v2/n2), -1.0, 1.0)))

def extract_euler(pu, qu, pl, ql, pw, qw, prev_vr=None):
    s_roll, s_pitch, s_yaw = mat_to_euler(quat_to_mat(*qu))
    _, w_pitch, w_yaw = mat_to_euler(np.dot(quat_to_mat(*ql).T, quat_to_mat(*qw)))
    result = {
        's_roll': s_roll, 's_pitch': s_pitch, 's_yaw': s_yaw,
        'elbow':  vec_angle(pl-pu, pw-pl),
        'w_pitch': w_pitch, 'w_yaw': w_yaw,
    }
    if prev_vr is not None:
        for key in ('s_roll', 's_pitch', 's_yaw', 'w_pitch', 'w_yaw'):
            if abs(result[key] - prev_vr[key]) > SPIKE_THRESH_DEG:
                result[key] = prev_vr[key]
    return result

def find_matching_joint_name(raw_name: str):
    cleaned = raw_name.lower().replace("_", "").replace(" ", "")
    if cleaned in ("lupperarm", "leftupperarm", "upperarml"): return "L_UpperArm"
    if cleaned in ("llowerarm", "leftlowerarm", "lowerarml"): return "L_LowerArm"
    if cleaned in ("lwristtwist", "leftwristtwist", "wristtwistl", "handl"): return "L_WristTwist"
    if cleaned in ("rupperarm", "rightupperarm", "upperarmr"): return "R_UpperArm"
    if cleaned in ("rlowerarm", "rightlowerarm", "lowerarmr"): return "R_LowerArm"
    if cleaned in ("rwristtwist", "rightwristtwist", "wristtwistr", "handr"): return "R_WristTwist"
    return None


# ════════════════════════════════════════════════════════════════════════════
#  [3] UDP 수신 — 읽기 전용. 모터로는 아무것도 보내지 않음
# ════════════════════════════════════════════════════════════════════════════
class UdpReader:
    def __init__(self, host, port):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((host, port))
        self.sock.setblocking(False)   # 논블로킹: 빠른 송신원에서도 poll()이 절대 멈추지 않음
        self.latest = {'L': None, 'R': None}       # (pu,qu,pl,ql,pw,qw)
        self.prev_euler = {'L': None, 'R': None}

    def poll(self, max_packets: int = 200):
        """
        현재 커널 소켓 버퍼에 쌓여있는 패킷만 비우고 즉시 반환한다.
        (논블로킹이므로 송신 속도와 무관하게 항상 빠르게 리턴 — hang 방지)
        """
        count = 0
        while count < max_packets:
            try:
                data, _ = self.sock.recvfrom(65535)
            except BlockingIOError:
                break
            except OSError:
                break
            count += 1
            try:
                msg = json.loads(data.decode('utf-8'))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not msg.get("active", False):
                continue
            joints = msg.get("joints", [])
            if not isinstance(joints, list):
                continue

            by_name = {}
            for j in joints:
                if not isinstance(j, dict): continue
                raw = j.get("name")
                if not raw: continue
                by_name[raw] = j
                matched = find_matching_joint_name(str(raw))
                if matched: by_name[matched] = j

            def parse_j(name):
                j = by_name.get(name)
                if not j: return None
                pos, rot = j.get("pos"), j.get("rot")
                if not isinstance(pos, (list, tuple)) or len(pos) < 3: return None
                if not isinstance(rot, (list, tuple)) or len(rot) < 4: return None
                try:
                    return (np.array([float(pos[0]), float(pos[1]), float(pos[2])]),
                            [float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3])])
                except (TypeError, ValueError):
                    return None

            for side, names in BONE_NAMES.items():
                up = parse_j(names['upper']); lo = parse_j(names['lower']); wr = parse_j(names['wrist'])
                if up and lo and wr:
                    self.latest[side] = (up[0], up[1], lo[0], lo[1], wr[0], wr[1])

    def read_euler(self, side):
        data = self.latest[side]
        if data is None: return None
        d = extract_euler(*data, prev_vr=self.prev_euler[side])
        self.prev_euler[side] = dict(d)
        return d


# ════════════════════════════════════════════════════════════════════════════
#  [4] 구간 녹화 / 통계 유틸 (단독 테스트 가능하도록 순수 함수로 분리)
# ════════════════════════════════════════════════════════════════════════════
def record_segment(reader: UdpReader, side: str, sec: float, label: str):
    samples = []
    t0 = time.time()
    print(f"  {C_CYAN}{label} ({sec:.1f}s){C_END}")
    while time.time() - t0 < sec:
        reader.poll()
        d = reader.read_euler(side)
        if d is not None:
            samples.append(dict(d))
        time.sleep(0.02)
    return samples

def seg_range(samples, key):
    if not samples: return 0.0
    vals = [s[key] for s in samples]
    return max(vals) - min(vals)

def seg_mean(samples, key):
    if not samples: return 0.0
    return sum(s[key] for s in samples) / len(samples)

def pick_best_var(active_samples, hold_samples, used_vars):
    """변화폭이 가장 큰, 아직 배정 안 된 변수를 고른다. (순수 함수 — 테스트 가능)"""
    candidates = [v for v in VARS if v not in used_vars]
    combined = active_samples + hold_samples
    ranges = {v: seg_range(combined, v) for v in candidates}
    best = max(ranges, key=ranges.get)
    return best, ranges

def compute_sign(delta_deg: float, desired_max: bool) -> int:
    """
    delta_deg   : hold 구간 평균 - baseline 평균 (실측된 변수 변화량)
    desired_max : 이 동작에서 로봇이 Max 방향으로 가야 하면 True, Min 방향이면 False
    """
    measured_positive = delta_deg > 0
    return +1 if desired_max == measured_positive else -1


# ════════════════════════════════════════════════════════════════════════════
#  [5] 조인트 1개 보정 (대화형)
# ════════════════════════════════════════════════════════════════════════════
def calibrate_joint(reader, side, jkey, instruction, used_vars):
    side_name = '왼팔' if side == 'L' else '오른팔'
    print(f"\n{C_BOLD}── {side_name} {jkey}: {instruction} ──{C_END}")
    input("  준비되면 Enter (먼저 가만히 정지 상태로 계세요)...")

    baseline = record_segment(reader, side, BASELINE_SEC, "[정지] 기준값 측정 중")
    print(f"  {C_GREEN}▶ 지금부터 동작! '{instruction}' 동작을 끝까지 천천히 1회 수행하세요.{C_END}")
    active = record_segment(reader, side, ACTIVE_SEC, "[동작] 끝까지 이동 중")
    hold   = record_segment(reader, side, HOLD_SEC,   "[유지] 그 자세로 정지 유지")
    record_segment(reader, side, RETURN_SEC, "[복귀] 원위치로 천천히 돌아오세요")

    if not active and not hold:
        print(f"  {C_RED}[경고] 이 구간에서 UDP 데이터를 받지 못했습니다. UE5 연결을 확인하세요.{C_END}")

    best_var, ranges = pick_best_var(active, hold, used_vars)
    base_mean = seg_mean(baseline, best_var)
    hold_mean = seg_mean(hold, best_var)
    delta = hold_mean - base_mean

    ranked = sorted(ranges.items(), key=lambda x: -x[1])
    print("  → 변화폭 비교: " + ", ".join(f"{v}={r:5.1f}°" for v, r in ranked))
    print(f"  → 배정된 변수: {C_BOLD}{best_var}{C_END}  (baseline 대비 변화량 {delta:+.1f}°)")

    while True:
        ans = input(
            f"  '{instruction}' 동작 시 로봇 {jkey}는 Max 방향과 Min 방향 중 "
            f"어디로 가야 합니까? (JOINT_LIMITS 기준) [max/min]: "
        ).strip().lower()
        if ans in ('max', 'min'):
            break
        print("    'max' 또는 'min' 으로 입력해주세요.")

    sign = compute_sign(delta, desired_max=(ans == 'max'))
    used_vars.add(best_var)

    return {'var': best_var, 'sign': sign, 'scale': 1.0, 'delta_deg': round(delta, 1)}


# ════════════════════════════════════════════════════════════════════════════
#  [6] 전체 흐름
# ════════════════════════════════════════════════════════════════════════════
def run_calibration(host, port, sides):
    reader = UdpReader(host, port)
    print(f"{C_CYAN}{'═'*64}{C_END}")
    print(f"{C_BOLD} AXIS 자동 보정  —  UDP {host}:{port} 수신 대기{C_END}")
    print(f"{C_CYAN}{'═'*64}{C_END}")
    print(f" {C_YELLOW}이 스크립트는 모터에 어떤 명령도 보내지 않습니다 (UDP 읽기 전용).{C_END}")
    input(" UE5가 연결되어 데이터가 들어오는 상태에서 Enter...")

    result = {}
    for side in sides:
        used_vars = set()
        axis_map = {}
        for jkey, instruction in SEQUENCE:
            axis_map[jkey] = calibrate_joint(reader, side, jkey, instruction, used_vars)
        result[side] = axis_map
    return result


def main():
    parser = argparse.ArgumentParser(description="UE5↔로봇 축 매핑 자동 보정 (읽기 전용, 모터 미제어)")
    parser.add_argument('--host', default=DEFAULT_UDP_IP)
    parser.add_argument('--port', type=int, default=DEFAULT_UDP_PORT)
    parser.add_argument('--side', choices=['L', 'R', 'both'], default='both')
    parser.add_argument('--out-dir', default='.')
    args = parser.parse_args()

    sides = ['L', 'R'] if args.side == 'both' else [args.side]
    result = run_calibration(args.host, args.port, sides)

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = os.path.join(args.out_dir, f"axis_mapping_{ts}.json")
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n{C_GREEN}{'═'*64}{C_END}")
    print(f"{C_BOLD} 완료! 결과 저장: {out_path}{C_END}")
    print(f"{C_GREEN}{'═'*64}{C_END}")
    for side, axis_map in result.items():
        print(f"\nAXIS_{side} = {{")
        for jkey, info in axis_map.items():
            print(f"    '{jkey}': ('{info['var']}', {info['sign']:+d}, {info['scale']}),  "
                  f"# Δ{info['delta_deg']:+.1f}°")
        print("}")

    print(f"\n{C_CYAN}메인 제어 스크립트 연동: load_axis_mapping.py의 안내를 참고하세요.{C_END}")


if __name__ == '__main__':
    main()
