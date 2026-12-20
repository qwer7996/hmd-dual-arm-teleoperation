#!/usr/bin/env python3
"""
VR ↔ 양팔 로봇 실시간 제어 통합 코드 (Dual Arm Mirror Mode + 3D Viz)
======================================================
[기능 요약]
1. UDP 통신(5000포트)으로 UE5에서 양팔(Left, Right) 쿼터니언 실시간 수신
2. ±180도 짐벌락 방지(Unwrap) 및 T-Pose 캘리브레이션
3. 좌/우 독립적 3D 가상 방어막(Virtual Wall) 적용 (충돌 위험 시 개별 차단)
4. GroupSyncWrite를 통한 14개 모터 동시 제어 (통신 지연 최소화)
5. 실시간 이중 패널 3D 시각화 (VR Live Streaming | Robot Arm Real-time Mapping)

[v2 보완사항 (통신 안정화)]
 • UDP_IP를 0.0.0.0으로 변경 → 우분투 모든 NIC에서 수신 (이전 <이전 고정 IP> bind 실패 해결)
 • 시작 시 로컬 IPv4 자동 검출 → UE5 RemoteIp 설정 가이드 출력
 • PASTED 검증 코드와 동일한 find_matching_joint_name() 본 이름 매퍼 이식
 • UDP 수신 로그(첫 5개 + 5초 주기 통계) 및 parse error 카운팅
 • parse_j의 type/length 가드 강화 → 깨진 패킷에 죽지 않음
 • argparse로 --host / --port CLI 인자 지원
"""

import sys, os, time, math, socket, threading, json, argparse, csv
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use('TkAgg')          # 비GUI 환경 오류 방지
import matplotlib.pyplot as plt
# ── 한글 폰트 설정 ──
plt.rcParams['font.family'] = 'NanumGothic'
plt.rcParams['axes.unicode_minus'] = False  # 마이너스 기호 깨짐 방지

from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ── Dynamixel SDK ─────────────────────────────────────────────────────────────
try:
    from dynamixel_sdk import (
        PortHandler, PacketHandler, COMM_SUCCESS,
        GroupSyncWrite,
        DXL_LOBYTE, DXL_HIBYTE,
        DXL_LOWORD, DXL_HIWORD,
    )
    DXL_OK = True
except ImportError:
    DXL_OK = False
    print("[ERROR] dynamixel_sdk 모듈을 찾을 수 없습니다.")
    sys.exit(1)

# ── 키 입력 (크로스 플랫폼) ───────────────────────────────────────────────────
if os.name != 'nt':
    import tty, termios
    def getch():
        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            return sys.stdin.read(1)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
else:
    import msvcrt
    def getch(): return msvcrt.getch().decode('utf-8', errors='ignore')


# ════════════════════════════════════════════════════════════════════════════
#  ① 설정 상수
# ════════════════════════════════════════════════════════════════════════════

# [수정] 모든 로컬 인터페이스에서 수신 (이전 공인 IP "<이전 고정 IP>"는 bind 불가)
# UE5는 우분투 PC의 사설 IP(192.168.x.x)를 RemoteIp로 지정해야 함
UDP_IP   = "0.0.0.0"
UDP_PORT = 5000

# ── 뼈대 ID (UE5 기준) ──
BONE_IDS_L = {'upper': 10, 'lower': 11, 'wrist': 19}
BONE_IDS_R = {'upper': 15, 'lower': 16, 'wrist': 45}

# ── Dynamixel ──
DEVICE_PORT      = '/dev/ttyACM0'
BAUDRATE         = 1000000
PROTOCOL         = 2.0

ADDR_DRIVE_MODE  = 10
ADDR_OP_MODE     = 11
ADDR_TORQUE      = 64
ADDR_PROFILE_ACC = 108
ADDR_PROFILE_VEL = 112
ADDR_GOAL_POS    = 116
ADDR_PRES_POS    = 132

TICKS   = 4096
CENTER  = 2048

MOTOR_IDS_L = {'J1':11, 'J2':12, 'J3':13, 'J4':14, 'J5':15, 'J6':16, 'JG':17}
MOTOR_IDS_R = {'J1':21, 'J2':22, 'J3':23, 'J4':24, 'J5':25, 'J6':26, 'JG':27}

# ── 관절 한계 및 홈 포지션 (Min, Max, Home) ──
JOINT_LIMITS_L = {
    'J1': ( -265.91,    51.72,  -103.00),
    'J2': (  -20.02,   193.38,  +178.55),
    'J3': ( -383.96,   377.10,    -4.18),
    'J4': (  -71.79,    79.61,   -44.63),
    'J5': ( -279.82,   -58.29,  -180.97),
    'J6': ( -424.65,   150.43,  -134.19),
    'JG': (    4.42,    94.65,    34.00),
}
JOINT_LIMITS_R = {
    'J1': (  -98.14,  240.64,   69.09),
    'J2': ( -185.82,  -10.79, -181.67),
    'J3': ( -450.00,   90.00, -181.12),
    'J4': (  -36.00,  116.65,   90.79),
    'J5': (   56.58,  272.92,  177.19),
    'J6': (    1.41,  365.00,  178.95),
    'JG': (  -60.00,   52.00,  -20.00),
}

try:
    # axis_auto_calibrate.py로 새로 보정했다면 가장 최근 axis_mapping_*.json이
    # 자동으로 로드됩니다. (보정 파일이 없으면 loader 내장 기본값으로 폴백)
    from axis_mapping_loader import load_axis_mapping
    AXIS_L, AXIS_R = load_axis_mapping()
except ImportError:
    print("[AXIS] axis_mapping_loader.py를 찾지 못해 내장 기본값을 사용합니다.")
    AXIS_L = {
        'J1': ('s_yaw',   -1, 1.0),  # 7/24 축 보정
        'J2': ('s_pitch', +1, 1.0),
        'J3': ('elbow',   +1, 1.0),
        'J4': ('s_roll',  +1, 1.0),
        'J5': ('w_pitch', -1, 1.0),  # 7/24 축 보정
        'J6': ('w_yaw',   +1, 1.0),
    }
    AXIS_R = {
        'J1': ('s_yaw',   +1, 1.0),
        'J2': ('s_pitch', +1, 1.0),
        'J3': ('elbow',   +1, 1.0),
        'J4': ('s_roll',  -1, 1.0),  # 오른팔 물리 역방향 보정
        'J5': ('w_pitch', +1, 1.0),
        'J6': ('w_yaw',   +1, 1.0),
    }

PLAY_TIME     = 45
PLAY_ACC_TIME = 15

EMA_ALPHA     = 0.4
DEADBAND_DEG  = 0.5

DYN_PROFILE_MIN_MS  = 30
DYN_PROFILE_MAX_MS  = 80
DYN_PROFILE_SCALE   = 0.8
SPIKE_THRESH_DEG    = 90.0

# ── 처리율 제한 (CPU 부하 및 실시간성 균형) ─────────────────────────────────
# UE5가 60Hz로 보내더라도 parsing/numpy는 아래 Hz로만 수행.
# recv는 항상 실행 → 소켓 버퍼 overflow 방지 + 최신 프레임 유지
RECV_PARSE_HZ   = 30    # UDP→로봇 반영 Hz (낮추면 CPU ↓, 응답성 ↓)
VIZ_UPDATE_HZ   = 15    # matplotlib 3D 갱신 Hz (낮추면 CPU ↓, 화면 부드러움 ↑)

C_END    = "\033[0m"
C_BOLD   = "\033[1m"
C_RED    = "\033[91m"
C_GREEN  = "\033[92m"
C_YELLOW = "\033[93m"
C_CYAN   = "\033[96m"


# ════════════════════════════════════════════════════════════════════════════
#  ② 수학 및 3D 가상 방어막 (Virtual Wall)
# ════════════════════════════════════════════════════════════════════════════

L1 = 18.5
L2 = 12.4
L3 = 19.0

# ── 시각화 전용 가상 몸통(Torso) 오프셋 ──────────────────────────────────────
# 왼팔/오른팔 어깨가 원점(0,0,0)에 겹쳐 보이는 문제 해결용.
# 이미 정의된 가상 방어막 경계(WALL_Y_MIN_L=+4 / WALL_Y_MIN_R=-4, 몸통 폭 8)를
# 그대로 재사용해 새 매직넘버 없이 일관성 유지. 충돌 판정(check_virtual_wall_*)
# 로직에는 영향 없음 — 오직 화면 표시 좌표(viz_data / viz_vr_data)에만 적용.
SHOULDER_OFFSET_Y = 4.0
SHOULDER_POS = {
    'L': np.array([0.0, +SHOULDER_OFFSET_Y, 0.0]),
    'R': np.array([0.0, -SHOULDER_OFFSET_Y, 0.0]),
}

WALL_Y_MAX_L   =  50.0
WALL_Y_MIN_L   =   4.0
WALL_X_FRONT_L =  10.0
WALL_X_BACK_L  = -10.0
WALL_Z_TOP_L   =   6.0
WALL_Z_BOT_L   = -35.0

WALL_Y_MAX_R   =  -4.0
WALL_Y_MIN_R   = -50.0
WALL_X_FRONT_R =  10.0
WALL_X_BACK_R  = -10.0
WALL_Z_TOP_R   =   6.0
WALL_Z_BOT_R   = -35.0


def check_virtual_wall_right(j1_deg, j2_deg, j3_deg, j5_deg):
    math_j1 = j1_deg - JOINT_LIMITS_R['J1'][2]
    math_j2 = j2_deg - JOINT_LIMITS_R['J2'][2]
    math_j3 = j3_deg - JOINT_LIMITS_R['J3'][2]
    math_j5 = j5_deg - JOINT_LIMITS_R['J5'][2]
    r1, r2, r3, r5 = map(math.radians, [math_j1, math_j2, math_j3, math_j5])

    elbow_x, elbow_z = L1 * math.sin(r2), -L1 * math.cos(r2)
    wrist_x, wrist_z = elbow_x + L2 * math.sin(r2+r3), elbow_z - L2 * math.cos(r2+r3)
    end_x,   end_z   = wrist_x + L3 * math.sin(r2+r3+r5), wrist_z - L3 * math.cos(r2+r3+r5)

    positions = [
        ("팔꿈치(R)", elbow_x*math.cos(r1), elbow_x*math.sin(r1), elbow_z),
        ("손목(R)",   wrist_x*math.cos(r1), wrist_x*math.sin(r1), wrist_z),
        ("손끝(R)",   end_x  *math.cos(r1), end_x  *math.sin(r1), end_z),
    ]
    for name, x, y, z in positions:
        if WALL_Y_MIN_R < y < WALL_Y_MAX_R and WALL_Z_BOT_R < z < WALL_Z_TOP_R and WALL_X_BACK_R < x < WALL_X_FRONT_R:
            return f"{name} 몸체 충돌"
    return None


def check_virtual_wall_left(j1_deg, j2_deg, j3_deg, j5_deg):
    math_j1 = j1_deg - JOINT_LIMITS_L['J1'][2]
    math_j2 = j2_deg - JOINT_LIMITS_L['J2'][2]
    math_j3 = j3_deg - JOINT_LIMITS_L['J3'][2]
    math_j5 = j5_deg - JOINT_LIMITS_L['J5'][2]
    r1, r2, r3, r5 = map(math.radians, [math_j1, math_j2, math_j3, math_j5])

    elbow_x, elbow_z = L1 * math.sin(r2), -L1 * math.cos(r2)
    wrist_x, wrist_z = elbow_x + L2 * math.sin(r2+r3), elbow_z - L2 * math.cos(r2+r3)
    end_x,   end_z   = wrist_x + L3 * math.sin(r2+r3+r5), wrist_z - L3 * math.cos(r2+r3+r5)

    positions = [
        ("팔꿈치(L)", elbow_x*math.cos(r1), elbow_x*math.sin(r1), elbow_z),
        ("손목(L)",   wrist_x*math.cos(r1), wrist_x*math.sin(r1), wrist_z),
        ("손끝(L)",   end_x  *math.cos(r1), end_x  *math.sin(r1), end_z),
    ]
    for name, x, y, z in positions:
        if WALL_Y_MIN_L < y < WALL_Y_MAX_L and WALL_Z_BOT_L < z < WALL_Z_TOP_L and WALL_X_BACK_L < x < WALL_X_FRONT_L:
            return f"{name} 몸체 충돌"
    return None


def update_robot_skeleton(side, j1, j2, j3, j5):
    limits = JOINT_LIMITS_L if side == 'L' else JOINT_LIMITS_R
    sx, sy, sz = SHOULDER_POS[side]
    r1, r2, r3, r5 = map(math.radians, [
        j1 - limits['J1'][2], j2 - limits['J2'][2],
        j3 - limits['J3'][2], j5 - limits['J5'][2],
    ])
    e_x, e_z = L1 * math.sin(r2), -L1 * math.cos(r2)
    w_x, w_z = e_x + L2 * math.sin(r2+r3), e_z - L2 * math.cos(r2+r3)
    f_x, f_z = w_x + L3 * math.sin(r2+r3+r5), w_z - L3 * math.cos(r2+r3+r5)

    viz_data[side] = [
        [sx, sy, sz],
        [sx + e_x*math.cos(r1), sy + e_x*math.sin(r1), sz + e_z],
        [sx + w_x*math.cos(r1), sy + w_x*math.sin(r1), sz + w_z],
        [sx + f_x*math.cos(r1), sy + f_x*math.sin(r1), sz + f_z],
    ]


def update_vr_skeleton(side, pu, pl, pw):
    el_vec = np.array(pl, dtype=float) - np.array(pu, dtype=float)
    wr_vec = np.array(pw, dtype=float) - np.array(pl, dtype=float)

    el_dir = el_vec / max(float(np.linalg.norm(el_vec)), 1e-6)
    wr_dir = wr_vec / max(float(np.linalg.norm(wr_vec)), 1e-6)

    shoulder = SHOULDER_POS[side].copy()
    elbow    = shoulder + el_dir * L1
    wrist    = elbow    + wr_dir * L2
    finger   = wrist    + wr_dir * L3

    bone_ids_map = BONE_IDS_L if side == 'L' else BONE_IDS_R
    viz_vr_data[side] = {
        'pts': [shoulder.tolist(), elbow.tolist(), wrist.tolist(), finger.tolist()],
        'ids': [bone_ids_map['upper'], bone_ids_map['lower'], bone_ids_map['wrist'], 0],
    }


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

def deg2tick(deg):
    t = CENTER + round((deg / 360.0) * TICKS)
    return t & 0xFFFFFFFF if t < 0 else t

def tick2deg(tick):
    if tick > 0x7FFFFFFF:
        tick -= 0x100000000
    return ((tick - CENTER) / TICKS) * 360.0

def clamp(v, mn, mx): return max(mn, min(mx, v))


# ════════════════════════════════════════════════════════════════════════════
#  [신규] 로컬 IP 자동 검출 + UE5 본 이름 매퍼 (PASTED 검증 코드 이식)
# ════════════════════════════════════════════════════════════════════════════

def find_local_ipv4_addresses() -> list[str]:
    """우분투 PC의 로컬 IPv4를 자동 검출 → UE5 RemoteIp 설정 가이드용."""
    addresses: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            address = info[4][0]
            if address and not address.startswith("127."):
                addresses.add(address)
    except OSError:
        pass

    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect(("8.8.8.8", 80))
        addresses.add(probe.getsockname()[0])
        probe.close()
    except OSError:
        pass

    return sorted(addresses)


def find_matching_joint_name(raw_name: str) -> str | None:
    """UE5 본 명명 규칙 차이로 인한 데이터 드롭을 방지하는 매퍼."""
    cleaned = raw_name.lower().replace("_", "").replace(" ", "")
    if cleaned in ("lupperarm", "leftupperarm", "upperarml"):
        return "L_UpperArm"
    if cleaned in ("llowerarm", "leftlowerarm", "lowerarml"):
        return "L_LowerArm"
    if cleaned in ("lwristtwist", "leftwristtwist", "wristtwistl", "handl"):
        return "L_WristTwist"
    if cleaned in ("rupperarm", "rightupperarm", "upperarmr"):
        return "R_UpperArm"
    if cleaned in ("rlowerarm", "rightlowerarm", "lowerarmr"):
        return "R_LowerArm"
    if cleaned in ("rwristtwist", "rightwristtwist", "wristtwistr", "handr"):
        return "R_WristTwist"
    return None


# ════════════════════════════════════════════════════════════════════════════
#  공유 전역 상태
# ════════════════════════════════════════════════════════════════════════════

viz_data = {
    'L': [[0, SHOULDER_OFFSET_Y, 0], [0, SHOULDER_OFFSET_Y, -L1],
          [0, SHOULDER_OFFSET_Y, -L1-L2], [0, SHOULDER_OFFSET_Y, -L1-L2-L3]],
    'R': [[0, -SHOULDER_OFFSET_Y, 0], [0, -SHOULDER_OFFSET_Y, -L1],
          [0, -SHOULDER_OFFSET_Y, -L1-L2], [0, -SHOULDER_OFFSET_Y, -L1-L2-L3]],
}

_default_ids_L = [BONE_IDS_L['upper'], BONE_IDS_L['lower'], BONE_IDS_L['wrist'], 0]
_default_ids_R = [BONE_IDS_R['upper'], BONE_IDS_R['lower'], BONE_IDS_R['wrist'], 0]
viz_vr_data = {
    'L': {'pts': [[0, SHOULDER_OFFSET_Y, 0], [0, SHOULDER_OFFSET_Y, -L1],
                  [0, SHOULDER_OFFSET_Y, -L1-L2], [0, SHOULDER_OFFSET_Y, -L1-L2-L3]],
          'ids': _default_ids_L},
    'R': {'pts': [[0, -SHOULDER_OFFSET_Y, 0], [0, -SHOULDER_OFFSET_Y, -L1],
                  [0, -SHOULDER_OFFSET_Y, -L1-L2], [0, -SHOULDER_OFFSET_Y, -L1-L2-L3]],
          'ids': _default_ids_R},
}

status_data = {
    'L_vr':    None,
    'R_vr':    None,
    'L_robot': None,
    'R_robot': None,
    'wall_L':  None,
    'wall_R':  None,
    'tpose_L': False,
    'tpose_R': False,
    'synced_L': False,
    'synced_R': False,
}

latest_vr_data   = {'LEFT': None, 'RIGHT': None}
is_running       = False
emergency_stop   = False
reset_tpose_flag = False
_dxl_ref         = None
_logger_ref      = None

# VR 조작자의 팔이 홈 위치 근처로 들어오기 전까지는 실제 로봇에 명령을 보내지 않기 위한 상태.
# 한번 True가 되면(=동기화 완료) 그 이후 VR이 홈에서 멀어져도 계속 로봇을 따라가며,
# T-Pose 재캘리브레이션('c') 또는 수동 홈 복귀('h') 시에만 다시 False로 초기화된다.
vr_synced_L = False
vr_synced_R = False

HOME_TOLERANCE_DEG = 5.0
JOINT_GUARD_MARGIN = 10.0
VR_SYNC_TOLERANCE_DEG = 15.0   # VR 조작자의 팔이 "홈 근처"로 인정되는 허용 오차(관절 각도 기준)


# ════════════════════════════════════════════════════════════════════════════
#  ③ VR 데이터 추출 및 관절 변환 로직
# ════════════════════════════════════════════════════════════════════════════

def extract_euler(pu, qu, pl, ql, pw, qw, prev_vr: dict | None = None):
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

def calculate_robot_angles(current_vr, last_vr, tpose, joint_limits, axis_map):
    if last_vr is not None:
        for key in current_vr.keys():
            if key == 'elbow': continue
            diff = current_vr[key] - last_vr[key]
            if diff > 180:    current_vr[key] -= 360
            elif diff < -180: current_vr[key] += 360

    last_vr_copy = dict(current_vr)
    robot_angles = {}
    for jkey, (var, sign, scale) in axis_map.items():
        deg = joint_limits[jkey][2] + sign * scale * (current_vr[var] - tpose[var])
        clamped = clamp(deg, joint_limits[jkey][0], joint_limits[jkey][1])
        robot_angles[jkey] = clamped

    robot_angles['JG'] = clamp(joint_limits['JG'][2], joint_limits['JG'][0], joint_limits['JG'][1])
    return robot_angles, last_vr_copy


def read_all_positions(ph, pk) -> dict:
    result = {'L': {}, 'R': {}}
    for jname, mid in MOTOR_IDS_L.items():
        tick, res, _ = pk.read4ByteTxRx(ph, mid, ADDR_PRES_POS)
        if res == COMM_SUCCESS: result['L'][jname] = tick2deg(tick)
    for jname, mid in MOTOR_IDS_R.items():
        tick, res, _ = pk.read4ByteTxRx(ph, mid, ADDR_PRES_POS)
        if res == COMM_SUCCESS: result['R'][jname] = tick2deg(tick)
    return result


def verify_home_position(ph, pk) -> bool:
    print(f"\n{C_CYAN}{'─'*60}{C_END}")
    print(f"{C_BOLD}  🏠 시작 전 홈 위치 확인{C_END}")
    print(f"\n  현재 각 관절 위치를 읽어 홈과 비교합니다...")

    pos = read_all_positions(ph, pk)
    all_ok = True
    issues = []

    for side_key, limits, label in [('L', JOINT_LIMITS_L, '왼팔'), ('R', JOINT_LIMITS_R, '오른팔')]:
        print(f"\n  [{label}]")
        for jname, (mn, mx, home) in limits.items():
            cur = pos[side_key].get(jname)
            if cur is None:
                print(f"    {jname}: ❌ 읽기 실패")
                issues.append(f"{label} {jname} 읽기 실패")
                all_ok = False
                continue
            diff = abs(cur - home)
            ok   = diff <= HOME_TOLERANCE_DEG
            mark = f"{C_GREEN}✅{C_END}" if ok else f"{C_RED}❌{C_END}"
            print(f"    {jname}: {mark} 현재 {cur:+7.2f}°  홈 {home:+7.2f}°  오차 {diff:5.2f}°")
            if not ok:
                all_ok = False
                issues.append(f"{label} {jname}")

    print()
    if all_ok:
        print(f"  {C_GREEN}✅ 전체 관절 홈 위치 확인 완료.{C_END}")
        return True
    else:
        print(f"  {C_RED}❌ 홈 위치 불일치 관절 발견. 안전을 확인하십시오.{C_END}")
        print(f"  {C_YELLOW}[f] 무시하고 강제 시작 | [q] 종료 -> {C_END}", end='', flush=True)
        k = getch().lower()
        return True if k == 'f' else False


def check_joint_guard(angles: dict, limits: dict, side_label: str) -> tuple[bool, list]:
    violations = []
    for jname, deg in angles.items():
        if jname not in limits: continue
        mn, mx, _ = limits[jname]
        if deg < mn - JOINT_GUARD_MARGIN or deg > mx + JOINT_GUARD_MARGIN:
            violations.append(f"{jname}={deg:.1f}°")
    return (len(violations) > 0, violations)


def _near_home(angles: dict, limits: dict, tol: float = VR_SYNC_TOLERANCE_DEG) -> bool:
    """VR로부터 계산된 목표 관절각(angles)이 모두 홈 위치 tol도 이내인지 확인.
    (AXIS_L/AXIS_R가 사용하는 J1~J6만 검사 — JG 그리퍼는 제외)"""
    for jname in ('J1', 'J2', 'J3', 'J4', 'J5', 'J6'):
        if jname not in angles or jname not in limits:
            return False
        if abs(angles[jname] - limits[jname][2]) > tol:
            return False
    return True


# ════════════════════════════════════════════════════════════════════════════
#  ④ Dynamixel H/W 클래스 (양팔 동시 제어)
# ════════════════════════════════════════════════════════════════════════════

class DualArmDxl:
    def __init__(self, port: str):
        self.ph = PortHandler(port)
        self.pk = PacketHandler(PROTOCOL)
        if not self.ph.openPort() or not self.ph.setBaudRate(BAUDRATE):
            raise IOError(f"포트 연결 실패: {port}")
        print(f"{C_CYAN}[DXL]{C_END} 14개 모터 하드웨어 연결 성공.")
        self._init_motors()

    def _init_motors(self):
        all_mids = list(MOTOR_IDS_L.values()) + list(MOTOR_IDS_R.values())
        for mid in all_mids:
            self.pk.write1ByteTxRx(self.ph, mid, ADDR_TORQUE,    0)
            self.pk.write1ByteTxRx(self.ph, mid, ADDR_OP_MODE,   4)
            self.pk.write1ByteTxRx(self.ph, mid, ADDR_DRIVE_MODE,4)
        # [범프리스(bumpless) 토크 인가] 토크를 켜기 전, 목표 위치(Goal Position)를
        # "현재 위치"로 미리 채워둔다. 그렇지 않으면 토크 ON 순간 이전 세션에 남아있던
        # Goal Position 값으로 팔이 갑자기 튈 수 있다 — 이후 go_home()이 실제 홈으로
        # 부드럽게 이동시키므로, 여기서는 "제자리에서 시작"만 보장하면 된다.
        for mid in all_mids:
            tick, res, _ = self.pk.read4ByteTxRx(self.ph, mid, ADDR_PRES_POS)
            if res == COMM_SUCCESS:
                self.pk.write4ByteTxRx(self.ph, mid, ADDR_GOAL_POS, tick)
        for mid in all_mids:
            self.pk.write1ByteTxRx(self.ph, mid, ADDR_TORQUE, 1)
        self._gsw = GroupSyncWrite(self.ph, self.pk, ADDR_GOAL_POS, 4)
        self.set_time_profile(PLAY_TIME, PLAY_ACC_TIME)
        self._last_play_ms = PLAY_TIME

    def set_time_profile(self, ms_time: int, ms_acc: int):
        all_mids = list(MOTOR_IDS_L.values()) + list(MOTOR_IDS_R.values())
        for mid in all_mids:
            self.pk.write4ByteTxRx(self.ph, mid, ADDR_PROFILE_VEL, ms_time)
            self.pk.write4ByteTxRx(self.ph, mid, ADDR_PROFILE_ACC, ms_acc)

    def write_arms(self, angles_L: dict, angles_R: dict):
        self._gsw.clearParam()
        written = False
        for side_map, angles in [(MOTOR_IDS_L, angles_L), (MOTOR_IDS_R, angles_R)]:
            if angles:
                for key, deg in angles.items():
                    t = deg2tick(deg)
                    param = [DXL_LOBYTE(DXL_LOWORD(t)), DXL_HIBYTE(DXL_LOWORD(t)),
                             DXL_LOBYTE(DXL_HIWORD(t)), DXL_HIBYTE(DXL_HIWORD(t))]
                    self._gsw.addParam(side_map[key], param)
                    written = True
        if written and not emergency_stop:
            self._gsw.txPacket()

    def write_arms_dynamic(self, angles_L: dict, angles_R: dict, prev_L: dict | None, prev_R: dict | None):
        max_delta = 0.0
        for angles, prev in [(angles_L, prev_L), (angles_R, prev_R)]:
            if angles and prev:
                for key, val in angles.items():
                    if key in prev: max_delta = max(max_delta, abs(val - prev[key]))

        play_ms = int(DYN_PROFILE_MAX_MS - max_delta * DYN_PROFILE_SCALE)
        play_ms = max(DYN_PROFILE_MIN_MS, min(DYN_PROFILE_MAX_MS, play_ms))
        acc_ms  = max(play_ms // 4, 8)

        if play_ms != self._last_play_ms:
            self.set_time_profile(play_ms, acc_ms)
            self._last_play_ms = play_ms

        self.write_arms(angles_L, angles_R)

    def go_home(self):
        homes_L = {k: clamp(v[2], v[0], v[1]) for k, v in JOINT_LIMITS_L.items()}
        homes_R = {k: clamp(v[2], v[0], v[1]) for k, v in JOINT_LIMITS_R.items()}
        self.set_time_profile(2000, 500)
        self.write_arms(homes_L, homes_R)
        time.sleep(2.0)
        self.set_time_profile(PLAY_TIME, PLAY_ACC_TIME)

    def close(self):
        for mid in list(MOTOR_IDS_L.values()) + list(MOTOR_IDS_R.values()):
            self.pk.write1ByteTxRx(self.ph, mid, ADDR_TORQUE, 0)
        self.ph.closePort()


class EulerLogger:
    """
    UE5에서 받은 원시 롤/피치/요(오일러) 값과, 그걸 AXIS_L/AXIS_R로 매핑한
    로봇 관절 각도(J1~J6)를 나란히 CSV로 기록.
    축 변환(부호/스케일) 보정 작업 시 입력값 대비 출력값을 바로 비교할 수 있어
    axis_auto_calibrate.py 없이도 raw 데이터로 상관관계를 직접 확인 가능.
    """
    FIELDNAMES = [
        'timestamp', 'side',
        's_roll', 's_pitch', 's_yaw', 'elbow', 'w_pitch', 'w_yaw',
        'J1', 'J2', 'J3', 'J4', 'J5', 'J6',
    ]
    FLUSH_EVERY = 30   # 약 1초(30Hz)마다 디스크에 flush

    def __init__(self, log_dir: str):
        os.makedirs(log_dir, exist_ok=True)
        fname = f"euler_log_{datetime.now():%Y%m%d_%H%M%S}.csv"
        self.path = os.path.join(log_dir, fname)
        self._fp = open(self.path, 'w', newline='', encoding='utf-8')
        self._writer = csv.DictWriter(self._fp, fieldnames=self.FIELDNAMES)
        self._writer.writeheader()
        self._fp.flush()
        self._row_count = 0
        self.enabled = True
        print(f"{C_GREEN}[LOG]{C_END} 오일러 로그 시작 → {self.path}")

    def write(self, side: str, vr_dict: dict, robot_angles: dict):
        if not self.enabled:
            return
        row = {
            'timestamp': f"{time.time():.3f}",
            'side': side,
            's_roll':  f"{vr_dict['s_roll']:.3f}",
            's_pitch': f"{vr_dict['s_pitch']:.3f}",
            's_yaw':   f"{vr_dict['s_yaw']:.3f}",
            'elbow':   f"{vr_dict['elbow']:.3f}",
            'w_pitch': f"{vr_dict['w_pitch']:.3f}",
            'w_yaw':   f"{vr_dict['w_yaw']:.3f}",
        }
        for j in ('J1', 'J2', 'J3', 'J4', 'J5', 'J6'):
            row[j] = f"{robot_angles.get(j, 0.0):.3f}"
        self._writer.writerow(row)

        self._row_count += 1
        if self._row_count % self.FLUSH_EVERY == 0:
            self._fp.flush()

    def toggle(self):
        self.enabled = not self.enabled
        state = "재개" if self.enabled else "일시정지"
        print(f"\n{C_YELLOW}[LOG] 오일러 로그 {state}{C_END}")

    def close(self):
        try:
            self._fp.flush()
            self._fp.close()
            print(f"{C_GREEN}[LOG]{C_END} 오일러 로그 저장 완료 → {self.path}")
        except Exception:
            pass


# ════════════════════════════════════════════════════════════════════════════
#  ⑤ 스레드 제어 루프 역동기화 필터
# ════════════════════════════════════════════════════════════════════════════

def udp_receive_loop():
    """[수정] 0.0.0.0 bind + 첫 5패킷 로그 + 5초 통계 + parse error 카운팅 + 본 이름 매퍼."""
    global latest_vr_data

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((UDP_IP, UDP_PORT))
    except OSError as exc:
        print(f"{C_RED}[UDP BIND FAILED]{C_END} {UDP_IP}:{UDP_PORT} → {exc}")
        return
    sock.settimeout(0.5)

    # ── 로컬 IP 안내 ───────────────────────────────────────────────────────
    local_ips = find_local_ipv4_addresses()
    local_ip_text = ", ".join(local_ips) if local_ips else "확인 불가"
    print(f"\n{C_CYAN}{'═'*78}{C_END}")
    print(f"{C_BOLD} [UDP RECEIVER]{C_END} bind = {UDP_IP}:{UDP_PORT}")
    print(f"  → 우분투 로컬 IP: {C_GREEN}{local_ip_text}{C_END}")
    print(f"  → 윈도우 UE5의 RemoteIp = {C_YELLOW}{local_ip_text}{C_END} 중 하나로 설정")
    print(f"  → 양쪽 PC가 동일 LAN에 있어야 하며, 우분투 방화벽 UDP {UDP_PORT} 허용 필요")
    print(f"     (예: sudo ufw allow {UDP_PORT}/udp)")
    print(f"{C_CYAN}{'═'*78}{C_END}\n")

    datagram_count    = 0   # recv된 총 패킷 수
    parse_count       = 0   # 실제 처리(parsing)한 패킷 수
    parse_error_count = 0
    last_stats_time   = time.time()
    start_time        = time.time()

    RECV_PARSE_DT = 1.0 / RECV_PARSE_HZ   # 처리 최소 간격 (초)
    last_parse_t  = 0.0                    # perf_counter 기반 마지막 처리 시각

    while not emergency_stop:
        try:
            data, sender = sock.recvfrom(65535)
        except socket.timeout:
            continue
        except OSError as exc:
            if not emergency_stop:
                print(f"{C_RED}[SOCKET ERR]{C_END} {exc}")
            break

        datagram_count += 1

        # ── Rate limiting ────────────────────────────────────────────────────
        # recv는 항상 실행해 소켓 버퍼를 비운다.
        # 처리(JSON parse + numpy)는 RECV_PARSE_HZ(=30Hz) 간격이 됐을 때만 실행.
        # → UE5가 60Hz로 보내도 절반은 조용히 드레인, CPU 약 50% 절약.
        now = time.perf_counter()
        if now - last_parse_t < RECV_PARSE_DT:
            continue
        last_parse_t = now
        parse_count += 1

        # 첫 5개 parse에서 연결 확인 로그
        if parse_count <= 5:
            elapsed = time.time() - start_time
            recv_hz  = datagram_count / max(elapsed, 0.001)
            parse_hz = parse_count    / max(elapsed, 0.001)
            print(f"{C_GREEN}[UDP PARSE #{parse_count}]{C_END} "
                  f"from={sender[0]}:{sender[1]} bytes={len(data)} "
                  f"recv={recv_hz:.1f}Hz parsed={parse_hz:.1f}Hz")
        # 이후 5초 주기 통계
        elif time.time() - last_stats_time > 5.0:
            elapsed  = time.time() - start_time
            recv_hz  = datagram_count / max(elapsed, 0.001)
            parse_hz = parse_count    / max(elapsed, 0.001)
            print(f"{C_CYAN}[UDP STATS]{C_END} recv={datagram_count}({recv_hz:.1f}Hz) "
                  f"parsed={parse_count}({parse_hz:.1f}Hz) "
                  f"dropped={datagram_count - parse_count} "
                  f"parse_err={parse_error_count} last={sender[0]}")
            last_stats_time = time.time()

        # ── JSON 파싱 (실패해도 죽지 않음) ─────────────────────────────────
        try:
            msg = json.loads(data.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            parse_error_count += 1
            if parse_error_count <= 3:
                print(f"{C_RED}[PARSE ERR]{C_END} {type(exc).__name__}: {exc}")
            continue

        if not msg.get("active", False):
            continue

        joints = msg.get("joints", [])
        if not isinstance(joints, list):
            continue

        # ── 본 이름 매퍼: 정확한 이름 + 다양한 표기법 둘 다 등록 ───────────
        joints_by_name = {}
        for j in joints:
            if not isinstance(j, dict): continue
            raw_name = j.get("name")
            if not raw_name: continue
            joints_by_name[raw_name] = j  # 원본 이름 보존 (백워드 호환)
            matched = find_matching_joint_name(str(raw_name))
            if matched:
                joints_by_name[matched] = j

        def parse_j(name):
            """pos(3), rot(4) 모두 있어야 valid."""
            j = joints_by_name.get(name)
            if not j: return None
            pos = j.get("pos")
            rot = j.get("rot")
            if not isinstance(pos, (list, tuple)) or len(pos) < 3: return None
            if not isinstance(rot, (list, tuple)) or len(rot) < 4: return None
            try:
                return (np.array([float(pos[0]), float(pos[1]), float(pos[2])], dtype=float),
                        [float(rot[0]), float(rot[1]), float(rot[2]), float(rot[3])])
            except (TypeError, ValueError):
                return None

        L_up, L_lo, L_wr = parse_j("L_UpperArm"), parse_j("L_LowerArm"), parse_j("L_WristTwist")
        if L_up and L_lo and L_wr:
            latest_vr_data['LEFT'] = (L_up[0], L_up[1], L_lo[0], L_lo[1], L_wr[0], L_wr[1])
            update_vr_skeleton('L', L_up[0], L_lo[0], L_wr[0])

        R_up, R_lo, R_wr = parse_j("R_UpperArm"), parse_j("R_LowerArm"), parse_j("R_WristTwist")
        if R_up and R_lo and R_wr:
            latest_vr_data['RIGHT'] = (R_up[0], R_up[1], R_lo[0], R_lo[1], R_wr[0], R_wr[1])
            update_vr_skeleton('R', R_up[0], R_lo[0], R_wr[0])


def _apply_ema_deadband(new_angles: dict, prev_angles: dict | None) -> dict:
    if prev_angles is None: return dict(new_angles)
    filtered = {}
    for joint, new_val in new_angles.items():
        prev_val = prev_angles.get(joint, new_val)
        ema_input = prev_val if abs(new_val - prev_val) < DEADBAND_DEG else new_val
        filtered[joint] = EMA_ALPHA * ema_input + (1.0 - EMA_ALPHA) * prev_val
    return filtered


def control_loop(dxl, euler_logger=None):
    global reset_tpose_flag, emergency_stop, vr_synced_L, vr_synced_R
    tpose_L, tpose_R = None, None
    last_vr_L, last_vr_R = None, None
    prev_filtered_L, prev_filtered_R = None, None
    prev_sent_L, prev_sent_R = None, None
    prev_euler_L, prev_euler_R = None, None

    LOOP_SEC = 0.03

    while not emergency_stop:
        t_start = time.perf_counter()

        if reset_tpose_flag:
            tpose_L = tpose_R = last_vr_L = last_vr_R = prev_filtered_L = prev_filtered_R = prev_sent_L = prev_sent_R = prev_euler_L = prev_euler_R = None
            reset_tpose_flag = False
            status_data['tpose_L'] = status_data['tpose_R'] = False
            # 재캘리브레이션 시 동기화 상태도 초기화 → VR이 다시 홈 근처로 와야 로봇이 움직인다
            vr_synced_L = vr_synced_R = False
            status_data['synced_L'] = status_data['synced_R'] = False

        if not is_running:
            time.sleep(LOOP_SEC)
            continue

        l_data, r_data = latest_vr_data['LEFT'], latest_vr_data['RIGHT']
        safe_L = safe_R = None

        # [왼팔 연산 및 임계값 가드 활성화]
        if l_data is not None:
            vr_dict = extract_euler(*l_data, prev_vr=prev_euler_L)
            prev_euler_L = dict(vr_dict)
            if tpose_L is None:
                tpose_L = dict(vr_dict)
                status_data['tpose_L'] = True
            robot_angles, last_vr_L = calculate_robot_angles(vr_dict, last_vr_L, tpose_L, JOINT_LIMITS_L, AXIS_L)
            if euler_logger: euler_logger.write('L', vr_dict, robot_angles)

            # 하드웨어 파손 방지용 임계가드 액티베이션 호출
            fail, detail = check_joint_guard(robot_angles, JOINT_LIMITS_L, "왼팔")
            if fail:
                print(f"\n🚨 [CRITICAL GUARD] 왼팔 한계 초과 셧다운: {detail}")
                emergency_stop = True; break

            warning_L = check_virtual_wall_left(robot_angles['J1'], robot_angles['J2'], robot_angles['J3'], robot_angles['J5'])
            status_data['wall_L'] = warning_L
            if not warning_L:
                safe_L = prev_filtered_L = _apply_ema_deadband(robot_angles, prev_filtered_L)

            disp = safe_L if safe_L else robot_angles
            update_robot_skeleton('L', disp['J1'], disp['J2'], disp['J3'], disp['J5'])
            status_data['L_vr'], status_data['L_robot'] = dict(vr_dict), dict(disp)

            # [동기화 게이트] VR 팔이 아직 홈 근처로 온 적이 없다면, 시각화(=disp)는 계속
            # 실시간으로 보여주되 실제 모터로는 절대 내보내지 않는다 (safe_L을 비움).
            # 한번 홈 근처에 들어오면 vr_synced_L=True로 래치되어 그 뒤로는 계속 로봇이 따라간다.
            if not vr_synced_L:
                if _near_home(robot_angles, JOINT_LIMITS_L):
                    vr_synced_L = True
                    status_data['synced_L'] = True
                    # 동기화 직전까지 EMA는 (전송되지 않던) 먼 자세를 계속 추적하고 있었을 수
                    # 있으므로, 처음 실제로 내보내는 값은 그 잔상 대신 "방금 홈 근처임을
                    # 확인한" robot_angles로 바로 초기화해 안전하게 시작한다.
                    safe_L = prev_filtered_L = dict(robot_angles)
                    print(f"\n{C_GREEN}[SYNC] 왼팔 — VR 자세가 홈 근처로 들어와 로봇 제어를 시작합니다.{C_END}")
                else:
                    safe_L = None

        # [오른팔 연산 및 임계값 가드 활성화]
        if r_data is not None:
            vr_dict = extract_euler(*r_data, prev_vr=prev_euler_R)
            prev_euler_R = dict(vr_dict)
            if tpose_R is None:
                tpose_R = dict(vr_dict)
                status_data['tpose_R'] = True
            robot_angles, last_vr_R = calculate_robot_angles(vr_dict, last_vr_R, tpose_R, JOINT_LIMITS_R, AXIS_R)
            if euler_logger: euler_logger.write('R', vr_dict, robot_angles)

            fail, detail = check_joint_guard(robot_angles, JOINT_LIMITS_R, "오른팔")
            if fail:
                print(f"\n🚨 [CRITICAL GUARD] 오른팔 한계 초과 셧다운: {detail}")
                emergency_stop = True; break

            warning_R = check_virtual_wall_right(robot_angles['J1'], robot_angles['J2'], robot_angles['J3'], robot_angles['J5'])
            status_data['wall_R'] = warning_R
            if not warning_R:
                safe_R = prev_filtered_R = _apply_ema_deadband(robot_angles, prev_filtered_R)

            disp = safe_R if safe_R else robot_angles
            update_robot_skeleton('R', disp['J1'], disp['J2'], disp['J3'], disp['J5'])
            status_data['R_vr'], status_data['R_robot'] = dict(vr_dict), dict(disp)

            # [동기화 게이트] 왼팔과 동일한 로직 — 오른팔도 독립적으로 홈 근처 진입을 확인한다.
            if not vr_synced_R:
                if _near_home(robot_angles, JOINT_LIMITS_R):
                    vr_synced_R = True
                    status_data['synced_R'] = True
                    safe_R = prev_filtered_R = dict(robot_angles)
                    print(f"\n{C_GREEN}[SYNC] 오른팔 — VR 자세가 홈 근처로 들어와 로봇 제어를 시작합니다.{C_END}")
                else:
                    safe_R = None

        if dxl is not None and (safe_L or safe_R):
            dxl.write_arms_dynamic(safe_L, safe_R, prev_sent_L, prev_sent_R)
            if safe_L: prev_sent_L = dict(safe_L)
            if safe_R: prev_sent_R = dict(safe_R)

        elapsed = time.perf_counter() - t_start
        if LOOP_SEC > elapsed: time.sleep(LOOP_SEC - elapsed)


def keyboard_input_loop():
    global is_running, emergency_stop, reset_tpose_flag, vr_synced_L, vr_synced_R
    while not emergency_stop:
        k = getch()
        if k == ' ':
            is_running = not is_running
            print(f"\n[{'▶ RUN' if is_running else '⏸ PAUSE'}]")
        elif k in ('c', 'C'):
            reset_tpose_flag = True
            print(f"\n{C_YELLOW}[T-Pose Calibrated]{C_END}")
        elif k in ('h', 'H'):
            is_running = False
            if _dxl_ref: _dxl_ref.go_home()
            # 수동으로 홈 복귀 후에도, VR이 다시 홈 근처로 와야 로봇이 재개되도록 재요구
            vr_synced_L = vr_synced_R = False
            status_data['synced_L'] = status_data['synced_R'] = False
        elif k in ('l', 'L'):
            if _logger_ref: _logger_ref.toggle()
        elif k in ('q', 'Q'):
            emergency_stop = True


# ════════════════════════════════════════════════════════════════════════════
#  ⑥ 시각화 엔진 (메인 스레드 완전 병렬 드로우)
# ════════════════════════════════════════════════════════════════════════════

def _style_3d_ax(ax, title: str):
    ax.set_facecolor('#0d0d1a')
    ax.set_title(title, color='white', fontsize=11, pad=10)
    ax.set_xlim([-40, 40]);  ax.set_ylim([-40, 40]);  ax.set_zlim([-55, 15])
    ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False
    ax.grid(True, color='#1a1a33', linewidth=0.5)

_ARM_COLOR = {
    'L': {'line': '#4488ff', 'marker': 'o'},
    'R': {'line': '#ff4455', 'marker': 'o'},
}

def run_visualization(dxl, euler_logger=None):
    plt.ion()
    fig = plt.figure(figsize=(14, 7), facecolor='#080810')
    gs = GridSpec(1, 2, figure=fig, bottom=0.15, top=0.88, left=0.05, right=0.95, wspace=0.25)

    # 상단 단축키 안내 (로그 옵션이 꺼져 있으면 [l]은 표시하지 않음)
    shortcuts = "[Space] 시작/정지   [c] T-Pose 캘리브레이션   [q] 토크 해제 및 종료"
    if euler_logger:
        shortcuts += "   [l] 오일러 로그 토글"
    fig.text(0.5, 0.945, shortcuts, ha='center', va='center',
              color='#cfcfe0', fontfamily='NanumGothic', fontsize=11)

    ax_vr = fig.add_subplot(gs[0, 0], projection='3d')
    ax_rb = fig.add_subplot(gs[0, 1], projection='3d')
    _style_3d_ax(ax_vr, "VR Streaming Teleoperation Spatials")
    _style_3d_ax(ax_rb, "Physical Kinematics Mapping Plane")

    # 고속 그래픽 플롯 리프레시용 라인 정의
    l_vr_l, = ax_vr.plot([], [], [], color=_ARM_COLOR['L']['line'], marker=_ARM_COLOR['L']['marker'], lw=3)
    l_vr_r, = ax_vr.plot([], [], [], color=_ARM_COLOR['R']['line'], marker=_ARM_COLOR['R']['marker'], lw=3)
    l_rb_l, = ax_rb.plot([], [], [], color=_ARM_COLOR['L']['line'], marker=_ARM_COLOR['L']['marker'], lw=3)
    l_rb_r, = ax_rb.plot([], [], [], color=_ARM_COLOR['R']['line'], marker=_ARM_COLOR['R']['marker'], lw=3)

    # 가상 몸통(양쪽 어깨 연결선) — 고정 위치라 루프 밖에서 1회만 그림
    for ax in (ax_vr, ax_rb):
        ax.plot([0, 0], [SHOULDER_OFFSET_Y, -SHOULDER_OFFSET_Y], [0, 0],
                color='#666680', lw=4, marker='s', markersize=5, zorder=1)

    st_text = fig.text(0.5, 0.04, '', ha='center', color='#ffffff', fontfamily='NanumGothic', fontsize=10)

    VIZ_DT = 1.0 / VIZ_UPDATE_HZ   # 프레임 간격 (초)

    while not emergency_stop and plt.fignum_exists(fig.number):
        t_frame = time.perf_counter()   # 프레임 시작 시각

        # VR 스켈레톤 추출 데이터 매핑
        for side, line in [('L', l_vr_l), ('R', l_vr_r)]:
            pts = viz_vr_data[side]['pts']
            x, y, z = zip(*pts)
            line.set_data(x, y)
            line.set_3d_properties(z)

        # 로봇 기하 FK 데이터 매핑
        for side, line in [('L', l_rb_l), ('R', l_rb_r)]:
            pts = viz_data[side]
            x, y, z = zip(*pts)
            line.set_data(x, y)
            line.set_3d_properties(z)

        # 하단 하드웨어 디스플레이 바 갱신
        w_l = "[WALL-L] " + status_data['wall_L'] if status_data['wall_L'] else "NORMAL"
        w_r = "[WALL-R] " + status_data['wall_R'] if status_data['wall_R'] else "NORMAL"
        s_l = "SYNCED" if status_data['synced_L'] else "WAITING(홈으로 오세요)"
        s_r = "SYNCED" if status_data['synced_R'] else "WAITING(홈으로 오세요)"
        st_text.set_text(
            f"SYSTEM STATUS | L:{s_l} {w_l} | R:{s_r} {w_r} | RUNNING: {is_running}"
        )

        fig.canvas.draw_idle()
        fig.canvas.flush_events()

        # 렌더링에 걸린 시간을 빼서 VIZ_DT 간격을 정밀하게 유지
        # (렌더링이 늦더라도 최대 VIZ_DT 이상 기다리지 않음)
        elapsed = time.perf_counter() - t_frame
        wait = VIZ_DT - elapsed
        if wait > 0:
            time.sleep(wait)


# ════════════════════════════════════════════════════════════════════════════
#  ⑦ 메인 오케스트레이션 실행 구조
# ════════════════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    # CLI 인자 (디버깅 편의)
    parser = argparse.ArgumentParser(description="VR ↔ Dual-Arm Robot Real-Time Controller")
    parser.add_argument("--host", default=UDP_IP, help="UDP bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=UDP_PORT, help=f"UDP port (default: {UDP_PORT})")
    parser.add_argument("--device", default=DEVICE_PORT, help=f"Dynamixel device port (default: {DEVICE_PORT})")
    parser.add_argument("--no-robot", action="store_true", help="실제 로봇 없이 시각화만 실행 (디버깅용)")
    parser.add_argument("--log-euler", action="store_true",
                         help="UE5 롤/피치/요 원시값 + 매핑된 로봇 각도를 CSV로 기록 (축 변환 보정용)")
    parser.add_argument("--log-dir", default="logs", help="오일러 로그 저장 디렉토리 (default: logs)")
    args = parser.parse_args()

    UDP_IP      = args.host
    UDP_PORT    = args.port
    DEVICE_PORT = args.device

    print(f"{C_CYAN}{'═'*65}{C_END}")
    print(f"{C_BOLD} 🦾 DUAL ARM VR REAL-TIME CONTROLLER {C_END} (방어막 + 3D 시각화)")
    print(f"{C_CYAN}{'═'*65}{C_END}")
    log_hint = "  |  [l] 오일러 로그 토글" if args.log_euler else ""
    print(f"  [Space] 제어 시작/정지  |  [c] T-Pose 영점 설정  |  [q] 토크 해제 및 종료{log_hint}\n")

    euler_logger = None
    if args.log_euler:
        euler_logger = EulerLogger(args.log_dir)
        _logger_ref = euler_logger

    dxl_hw = None
    if DXL_OK and not args.no_robot:
        try:
            dxl_hw = DualArmDxl(DEVICE_PORT)
            _dxl_ref = dxl_hw

            # [자동 홈 이동] VR 통신을 시작하기 전에, 사람이 손으로 잡아줄 필요 없이
            # 로봇이 스스로 설정된 홈 위치까지 저속(2초 프로파일)으로 이동한다.
            # (_init_motors()에서 이미 "현재 위치 = 목표 위치"로 범프리스 토크 인가를 했으므로
            #  여기서부터는 정말로 홈까지의 이동만 부드럽게 수행하면 된다.)
            print(f"\n{C_CYAN}[HOME]{C_END} VR 연결 전, 로봇을 홈 위치로 자동 이동합니다...")
            dxl_hw.go_home()

            if not verify_home_position(dxl_hw.ph, dxl_hw.pk):
                dxl_hw.close()
                sys.exit(0)
        except Exception as hardware_err:
            print(f"하드웨어 인터페이스 초기화 실패: {hardware_err}")
            sys.exit(1)
    elif args.no_robot:
        print(f"{C_YELLOW}[--no-robot] 로봇 없이 UDP 수신 + 시각화만 실행합니다.{C_END}\n")

    # 비동기 스레드 풀 할당
    t_udp = threading.Thread(target=udp_receive_loop, daemon=True)
    t_cnt = threading.Thread(target=control_loop, args=(dxl_hw, euler_logger), daemon=True)
    t_kbd = threading.Thread(target=keyboard_input_loop, daemon=True)

    t_udp.start()
    t_cnt.start()
    t_kbd.start()

    try:
        run_visualization(dxl_hw, euler_logger)
    except KeyboardInterrupt:
        pass
    finally:
        emergency_stop = True
        print(f"\n{C_YELLOW}[시스템] 제어 루프를 안전하게 종료하고 모터 토크를 해제합니다.{C_END}")
        if dxl_hw:
            dxl_hw.close()
        if euler_logger:
            euler_logger.close()
