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

[버그 수정 내역]
- check_virtual_wall_right 이중 호출 제거
- update_skeleton_pos 실제 호출 추가 (control_loop 내)
- keyboard_input_loop 스레드 시작 추가
- run_visualization main 스레드 점유 방식으로 수정
- viz_vr_data 전역 추가 (VR 본 위치 시각화용)
- status_data 전역 추가 (하단 상태바용)
"""

import sys, os, time, math, socket, threading, json
import numpy as np
import matplotlib
matplotlib.use('TkAgg')          # 비GUI 환경 오류 방지; Qt5Agg로 교체 가능
import matplotlib.pyplot as plt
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

UDP_IP   = "0.0.0.0"
UDP_PORT = 5000

# ── 뼈대 ID (UE5 기준) ──
# 왼팔: 10(어깨), 11(팔꿈치), 19(손목)
# 오른팔: 15(어깨), 16(팔꿈치), 45(손목)
BONE_IDS_L = {'upper': 10, 'lower': 11, 'wrist': 19}
BONE_IDS_R = {'upper': 15, 'lower': 16, 'wrist': 45}

# ── Dynamixel ──
DEVICE_PORT      = '/dev/ttyUSB0'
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

# 모터 ID 매핑
MOTOR_IDS_L = {'J1':11, 'J2':12, 'J3':13, 'J4':14, 'J5':15, 'J6':16, 'JG':17}
MOTOR_IDS_R = {'J1':21, 'J2':22, 'J3':23, 'J4':24, 'J5':25, 'J6':26, 'JG':27}

# ── 관절 한계 및 홈 포지션 (Min, Max, Home) ──
JOINT_LIMITS_L = {
    'J1': (-484.01, -314.21, -361.76),
    'J2': (-324.84, -172.44, -176.75),
    'J3': (-358.07,   -1.32, -183.16),
    'J4': (-206.28,  -54.14, -177.54),
    'J5': (-273.25,  -56.51, -179.03),
    'J6': (-360.26,    0.09, -178.07),
    'JG': (-368.61, -254.18, -323.88),
}

JOINT_LIMITS_R = {
    'J1': (   29.14,  191.64,   66.09),
    'J2': ( -185.82,  -31.79, -181.67),
    'J3': (  -69.47,  432.81, +181.12),
    'J4': (  -36.58,  116.65,   90.79),
    'J5': (   56.58,  272.92,  177.19),
    'J6': ( -339.47,  -17.10, -178.95),
    'JG': (  -70.00,   55.00,  -20.00),
}

# ── 로봇 축 매핑 (VR변수, 방향, 비율) ──
AXIS_L = {
    'J1': ('s_yaw',   +1, 1.0),
    'J2': ('s_pitch', +1, 1.0),
    'J3': ('elbow',   +1, 1.0),
    'J4': ('s_roll',  +1, 1.0),
    'J5': ('w_pitch', +1, 1.0),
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

# UI 색상 정의
C_END    = "\033[0m"
C_BOLD   = "\033[1m"
C_RED    = "\033[91m"
C_GREEN  = "\033[92m"
C_YELLOW = "\033[93m"
C_CYAN   = "\033[96m"


# ════════════════════════════════════════════════════════════════════════════
#  ② 수학 및 3D 가상 방어막 (Virtual Wall)
# ════════════════════════════════════════════════════════════════════════════

L1 = 18.5  # 어깨 ~ 팔꿈치 (cm)
L2 = 12.4  # 팔꿈치 ~ 손목  (cm)
L3 = 19.0  # 손목 ~ 손끝   (cm)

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
    """FK로 로봇 팔 3D 좌표 계산 → viz_data 업데이트 (시각화용)"""
    limits = JOINT_LIMITS_L if side == 'L' else JOINT_LIMITS_R
    r1, r2, r3, r5 = map(math.radians, [
        j1 - limits['J1'][2], j2 - limits['J2'][2],
        j3 - limits['J3'][2], j5 - limits['J5'][2],
    ])
    e_x, e_z = L1 * math.sin(r2), -L1 * math.cos(r2)
    w_x, w_z = e_x + L2 * math.sin(r2+r3), e_z - L2 * math.cos(r2+r3)
    f_x, f_z = w_x + L3 * math.sin(r2+r3+r5), w_z - L3 * math.cos(r2+r3+r5)

    viz_data[side] = [
        [0, 0, 0],
        [e_x*math.cos(r1), e_x*math.sin(r1), e_z],
        [w_x*math.cos(r1), w_x*math.sin(r1), w_z],
        [f_x*math.cos(r1), f_x*math.sin(r1), f_z],
    ]


def update_vr_skeleton(side, pu, pl, pw):
    """UE5 본 위치를 어깨 원점 기준, 로봇 팔 길이 스케일로 변환 → viz_vr_data 업데이트
    pu/pl/pw: np.ndarray (어깨/팔꿈치/손목) — UE5 세계 좌표 (cm)
    좌표 변환: UE5(X앞, Y오른, Z위) → 디스플레이(X앞, Y옆, Z위)
    ※ 하드웨어 설치 방향에 따라 축 부호 조정 가능
    """
    el_vec = np.array(pl, dtype=float) - np.array(pu, dtype=float)
    wr_vec = np.array(pw, dtype=float) - np.array(pl, dtype=float)

    el_dir = el_vec / max(float(np.linalg.norm(el_vec)), 1e-6)
    wr_dir = wr_vec / max(float(np.linalg.norm(wr_vec)), 1e-6)

    # 로봇 팔 길이로 스케일 (방향만 사용, 길이는 로봇 기준)
    shoulder = np.array([0.0, 0.0, 0.0])
    elbow    = shoulder + el_dir * L1
    wrist    = elbow    + wr_dir * L2
    finger   = wrist    + wr_dir * L3

    bone_ids_map = BONE_IDS_L if side == 'L' else BONE_IDS_R
    viz_vr_data[side] = {
        'pts': [shoulder.tolist(), elbow.tolist(), wrist.tolist(), finger.tolist()],
        'ids': [bone_ids_map['upper'], bone_ids_map['lower'], bone_ids_map['wrist'], 0],
    }


# 기본 수학 함수들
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

def clamp(v, mn, mx): return max(mn, min(mx, v))


# ════════════════════════════════════════════════════════════════════════════
#  공유 전역 상태
# ════════════════════════════════════════════════════════════════════════════

# 로봇 FK 시각화 좌표 (어깨 원점, 로봇 cm)
viz_data = {
    'L': [[0,0,0], [0,0,-L1], [0,0,-L1-L2], [0,0,-L1-L2-L3]],
    'R': [[0,0,0], [0,0,-L1], [0,0,-L1-L2], [0,0,-L1-L2-L3]],
}

# VR 본 시각화 좌표 (어깨 기준, 로봇 스케일 정규화)
_default_ids_L = [BONE_IDS_L['upper'], BONE_IDS_L['lower'], BONE_IDS_L['wrist'], 0]
_default_ids_R = [BONE_IDS_R['upper'], BONE_IDS_R['lower'], BONE_IDS_R['wrist'], 0]
viz_vr_data = {
    'L': {'pts': [[0,0,0],[0,0,-L1],[0,0,-L1-L2],[0,0,-L1-L2-L3]], 'ids': _default_ids_L},
    'R': {'pts': [[0,0,0],[0,0,-L1],[0,0,-L1-L2],[0,0,-L1-L2-L3]], 'ids': _default_ids_R},
}

# 하단 상태바 데이터
status_data = {
    'L_vr':    None,   # extract_euler 결과 dict
    'R_vr':    None,
    'L_robot': None,   # 관절 각도 dict (J1~J6)
    'R_robot': None,
    'wall_L':  None,   # 방어막 경고 문자열 or None
    'wall_R':  None,
    'tpose_L': False,
    'tpose_R': False,
}

latest_vr_data  = {'LEFT': None, 'RIGHT': None}
is_running      = False
emergency_stop  = False
reset_tpose_flag = False
_dxl_ref        = None   # keyboard_input_loop에서 dxl 접근용


# ════════════════════════════════════════════════════════════════════════════
#  ③ VR 데이터 추출 및 관절 변환 로직
# ════════════════════════════════════════════════════════════════════════════

def extract_euler(pu, qu, pl, ql, pw, qw):
    s_roll, s_pitch, s_yaw = mat_to_euler(quat_to_mat(*qu))
    _, w_pitch, w_yaw = mat_to_euler(np.dot(quat_to_mat(*ql).T, quat_to_mat(*qw)))
    return {
        's_roll': s_roll, 's_pitch': s_pitch, 's_yaw': s_yaw,
        'elbow':  vec_angle(pl-pu, pw-pl),
        'w_pitch': w_pitch, 'w_yaw': w_yaw,
    }

def calculate_robot_angles(current_vr, last_vr, tpose, joint_limits, axis_map):
    # Unwrap Euler Angles (±180도 짐벌락 플립 방지)
    if last_vr is not None:
        for key in current_vr.keys():
            if key == 'elbow': continue
            diff = current_vr[key] - last_vr[key]
            if diff > 180:   current_vr[key] -= 360
            elif diff < -180: current_vr[key] += 360

    last_vr_copy = dict(current_vr)
    robot_angles = {}
    for jkey, (var, sign, scale) in axis_map.items():
        deg = joint_limits[jkey][2] + sign * scale * (current_vr[var] - tpose[var])
        robot_angles[jkey] = clamp(deg, joint_limits[jkey][0], joint_limits[jkey][1])

    robot_angles['JG'] = clamp(joint_limits['JG'][2], joint_limits['JG'][0], joint_limits['JG'][1])
    return robot_angles, last_vr_copy


# ════════════════════════════════════════════════════════════════════════════
#  ④ Dynamixel H/W 클래스 (양팔 동시 제어)
# ════════════════════════════════════════════════════════════════════════════

class DualArmDxl:
    def __init__(self, port: str):
        self.ph = PortHandler(port)
        self.pk = PacketHandler(PROTOCOL)
        if not self.ph.openPort() or not self.ph.setBaudRate(BAUDRATE):
            raise IOError(f"포트 연결 실패: {port}")
        print(f"\033[96m[DXL]\033[0m 14개 모터 연결 성공: {port}")
        self._init_motors()

    def _init_motors(self):
        all_mids = list(MOTOR_IDS_L.values()) + list(MOTOR_IDS_R.values())
        for mid in all_mids:
            self.pk.write1ByteTxRx(self.ph, mid, ADDR_TORQUE,    0)
            self.pk.write1ByteTxRx(self.ph, mid, ADDR_OP_MODE,   4)   # 확장 위치 제어
            self.pk.write1ByteTxRx(self.ph, mid, ADDR_DRIVE_MODE,4)   # Time-based Profile
            self.pk.write1ByteTxRx(self.ph, mid, ADDR_TORQUE,    1)
        self._gsw = GroupSyncWrite(self.ph, self.pk, ADDR_GOAL_POS, 4)
        self.set_time_profile(PLAY_TIME, PLAY_ACC_TIME)

    def set_time_profile(self, ms_time: int, ms_acc: int):
        all_mids = list(MOTOR_IDS_L.values()) + list(MOTOR_IDS_R.values())
        for mid in all_mids:
            self.pk.write4ByteTxRx(self.ph, mid, ADDR_PROFILE_VEL, ms_time)
            self.pk.write4ByteTxRx(self.ph, mid, ADDR_PROFILE_ACC, ms_acc)

    def write_arms(self, angles_L: dict, angles_R: dict):
        self._gsw.clearParam()
        written = False
        for key, deg in (angles_L or {}).items():
            t = deg2tick(deg)
            param = [DXL_LOBYTE(DXL_LOWORD(t)), DXL_HIBYTE(DXL_LOWORD(t)),
                     DXL_LOBYTE(DXL_HIWORD(t)), DXL_HIBYTE(DXL_HIWORD(t))]
            self._gsw.addParam(MOTOR_IDS_L[key], param)
            written = True
        for key, deg in (angles_R or {}).items():
            t = deg2tick(deg)
            param = [DXL_LOBYTE(DXL_LOWORD(t)), DXL_HIBYTE(DXL_LOWORD(t)),
                     DXL_LOBYTE(DXL_HIWORD(t)), DXL_HIBYTE(DXL_HIWORD(t))]
            self._gsw.addParam(MOTOR_IDS_R[key], param)
            written = True
        if written:
            self._gsw.txPacket()

    def go_home(self):
        homes_L = {k: clamp(v[2], v[0], v[1]) for k, v in JOINT_LIMITS_L.items()}
        homes_R = {k: clamp(v[2], v[0], v[1]) for k, v in JOINT_LIMITS_R.items()}
        self.set_time_profile(2000, 500)
        self.write_arms(homes_L, homes_R)
        time.sleep(2.0)
        self.set_time_profile(PLAY_TIME, PLAY_ACC_TIME)

    def close(self):
        if self.ph.is_open:
            for mid in list(MOTOR_IDS_L.values()) + list(MOTOR_IDS_R.values()):
                self.pk.write1ByteTxRx(self.ph, mid, ADDR_TORQUE, 0)
            self.ph.closePort()


# ════════════════════════════════════════════════════════════════════════════
#  ⑤ 스레드: UDP 수신 / 제어 루프 / 키보드
# ════════════════════════════════════════════════════════════════════════════

def udp_receive_loop():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((UDP_IP, UDP_PORT))
    sock.settimeout(0.5)

    while not emergency_stop:
        try:
            data, _ = sock.recvfrom(4096)
            msg   = json.loads(data.decode('utf-8'))
            bones = {b['bone']: b for b in msg}

            # ── 왼팔 파싱 ──
            u_l, l_l, w_l = BONE_IDS_L['upper'], BONE_IDS_L['lower'], BONE_IDS_L['wrist']
            if {u_l, l_l, w_l}.issubset(bones.keys()):
                pu = np.array(bones[u_l]['pos'])
                qu = bones[u_l]['rot']
                pl = np.array(bones[l_l]['pos'])
                ql = bones[l_l]['rot']
                pw = np.array(bones[w_l]['pos'])
                qw = bones[w_l]['rot']
                latest_vr_data['LEFT'] = (pu, qu, pl, ql, pw, qw)
                update_vr_skeleton('L', pu, pl, pw)   # ★ VR 시각화 갱신

            # ── 오른팔 파싱 ──
            u_r, l_r, w_r = BONE_IDS_R['upper'], BONE_IDS_R['lower'], BONE_IDS_R['wrist']
            if {u_r, l_r, w_r}.issubset(bones.keys()):
                pu = np.array(bones[u_r]['pos'])
                qu = bones[u_r]['rot']
                pl = np.array(bones[l_r]['pos'])
                ql = bones[l_r]['rot']
                pw = np.array(bones[w_r]['pos'])
                qw = bones[w_r]['rot']
                latest_vr_data['RIGHT'] = (pu, qu, pl, ql, pw, qw)
                update_vr_skeleton('R', pu, pl, pw)   # ★ VR 시각화 갱신

        except socket.timeout:
            pass
        except Exception:
            pass


def control_loop(dxl):
    global reset_tpose_flag

    tpose_L, tpose_R   = None, None
    last_vr_L, last_vr_R = None, None

    # --- [필터용 변수 추가] ---
    prev_angles_L = None
    prev_angles_R = None
    
    # ALPHA: 필터 강도 (0.0 ~ 1.0)
    # 1.0에 가까울수록 반응이 빠르지만 떨림이 생기고, 
    # 0.0에 가까울수록 부드럽지만 반응이 느려집니다. (0.3 ~ 0.5 추천)
    ALPHA = 0.4  
    # --------------------------

    while not emergency_stop:
        time.sleep(0.03)   # ≈30 Hz

        if reset_tpose_flag:
            tpose_L = tpose_R = None
            last_vr_L = last_vr_R = None
            reset_tpose_flag = False
            status_data['tpose_L'] = False
            status_data['tpose_R'] = False

        if not is_running:
            continue

        l_data = latest_vr_data['LEFT']
        r_data = latest_vr_data['RIGHT']
        safe_L = safe_R = None

        # ── 왼팔 처리 ──
        if l_data is not None:
            vr_dict = extract_euler(*l_data)
            if tpose_L is None:
                tpose_L = dict(vr_dict)
                status_data['tpose_L'] = True
            robot_angles, last_vr_L = calculate_robot_angles(
                vr_dict, last_vr_L, tpose_L, JOINT_LIMITS_L, AXIS_L)

            # ★ 로봇 FK 시각화 갱신
            update_robot_skeleton('L',
                robot_angles['J1'], robot_angles['J2'],
                robot_angles['J3'], robot_angles['J5'])

            # 상태바 업데이트
            status_data['L_vr']    = dict(vr_dict)
            status_data['L_robot'] = dict(robot_angles)

            warning_L = check_virtual_wall_left(
                robot_angles['J1'], robot_angles['J2'],
                robot_angles['J3'], robot_angles['J5'])
            status_data['wall_L'] = warning_L

            if warning_L:
                sys.stdout.write(f"\r\033[91m🚨 [왼팔 방어막 작동] {warning_L} 차단됨!\033[0m           \n")
            else:
                safe_L = robot_angles

        # ── 오른팔 처리 ──
        if r_data is not None:
            vr_dict = extract_euler(*r_data)
            if tpose_R is None:
                tpose_R = dict(vr_dict)
                status_data['tpose_R'] = True
            robot_angles, last_vr_R = calculate_robot_angles(
                vr_dict, last_vr_R, tpose_R, JOINT_LIMITS_R, AXIS_R)

            # ★ 로봇 FK 시각화 갱신
            update_robot_skeleton('R',
                robot_angles['J1'], robot_angles['J2'],
                robot_angles['J3'], robot_angles['J5'])

            # 상태바 업데이트
            status_data['R_vr']    = dict(vr_dict)
            status_data['R_robot'] = dict(robot_angles)

            # ★ 버그 수정: 이중 호출 제거 (원본에 중복 있었음)
            warning_R = check_virtual_wall_right(
                robot_angles['J1'], robot_angles['J2'],
                robot_angles['J3'], robot_angles['J5'])
            status_data['wall_R'] = warning_R

            if warning_R:
                sys.stdout.write(f"\r\033[91m🚨 [오른팔 방어막 작동] {warning_R} 차단됨!\033[0m         \n")
            else:
                safe_R = robot_angles
                
# --- [EMA 필터 적용 시작] ---
        # 1. 왼팔 필터링 (왼팔 데이터가 있을 때만)
        if safe_L is not None:
            if prev_angles_L is None:
                prev_angles_L = safe_L.copy() # 첫 데이터 복사
            else:
                for k in safe_L: # J1~JG 각 모터별로 EMA 공식 적용
                    safe_L[k] = (ALPHA * safe_L[k]) + ((1.0 - ALPHA) * prev_angles_L[k])
                prev_angles_L = safe_L.copy() # 과거 값 업데이트

        # 2. 오른팔 필터링 (오른팔 데이터가 있을 때만)
        if safe_R is not None:
            if prev_angles_R is None:
                prev_angles_R = safe_R.copy()
            else:
                for k in safe_R:
                    safe_R[k] = (ALPHA * safe_R[k]) + ((1.0 - ALPHA) * prev_angles_R[k])
                prev_angles_R = safe_R.copy()
        # --- [EMA 필터 적용 끝] ---

        # ── 동시 전송 ──
        # 필터링을 거쳐 부드러워진 safe_L, safe_R을 모터로 전송
        if dxl is not None and (safe_L or safe_R):
            dxl.write_arms(safe_L, safe_R)


def keyboard_input_loop():
    """키보드 입력 전용 스레드 (시각화와 분리)"""
    global is_running, emergency_stop, reset_tpose_flag

    while not emergency_stop:
        k = getch()
        if k == ' ':
            is_running = not is_running
            print(f"\n[{'▶ 수신 및 제어 시작' if is_running else '⏸ 제어 일시정지'}]")
        elif k in ('c', 'C'):
            reset_tpose_flag = True
            print(f"\n{C_YELLOW}[T-Pose 재설정]{C_END} 현재 자세를 기준 0도로 새로 설정합니다.")
        elif k in ('h', 'H'):
            is_running = False
            print(f"\n{C_CYAN}🏠 홈 위치로 부드럽게 이동 중...{C_END}")
            if _dxl_ref is not None:
                _dxl_ref.go_home()
        elif k in ('q', 'Q'):
            emergency_stop = True


# ════════════════════════════════════════════════════════════════════════════
#  ⑥ 시각화 (메인 스레드 점유 — matplotlib 요구사항)
# ════════════════════════════════════════════════════════════════════════════

def _style_3d_ax(ax, title: str):
    """3D 서브플롯 공통 스타일 적용"""
    ax.set_facecolor('#0d0d1a')
    ax.set_title(title, color='white', fontsize=11, pad=10)
    ax.set_xlim([-40, 40]);  ax.set_ylim([-40, 40]);  ax.set_zlim([-55, 15])
    ax.set_xlabel('X', color='#666688', fontsize=8)
    ax.set_ylabel('Y', color='#666688', fontsize=8)
    ax.set_zlabel('Z', color='#666688', fontsize=8)
    ax.tick_params(colors='#555577', labelsize=7)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor('#1a1a33')
    ax.yaxis.pane.set_edgecolor('#1a1a33')
    ax.zaxis.pane.set_edgecolor('#1a1a33')
    ax.grid(True, color='#1a1a33', linewidth=0.5)


# 팔별 색상 정의
_ARM_COLOR = {
    'L': {'line': '#4488ff', 'joints': ['#88aaff', '#aabbff', '#ccddff', '#ddeeff']},
    'R': {'line': '#ff4455', 'joints': ['#ff7788', '#ff9999', '#ffaabb', '#ffcccc']},
}


def run_visualization(dxl):
    """Matplotlib 시각화 루프 — 반드시 메인 스레드에서 호출해야 함."""
    start_time = time.time()

    plt.ion()
    fig = plt.figure(figsize=(14, 8), facecolor='#080810')
    try:
        fig.canvas.manager.set_window_title('Kinetic Obscura — Dual Arm VR Control')
    except Exception:
        pass

    # 서브플롯 레이아웃 (상하 여백으로 상태바 영역 확보)
    gs = GridSpec(1, 2, figure=fig, top=0.87, bottom=0.17, left=0.05, right=0.97,
                  wspace=0.3)
    ax_vr    = fig.add_subplot(gs[0, 0], projection='3d')
    ax_robot = fig.add_subplot(gs[0, 1], projection='3d')

    # 상단 상태 텍스트 (2줄)
    top_status = fig.text(
        0.5, 0.955, '', ha='center', va='top',
        fontsize=9, color='#ddddff', fontfamily='monospace',
        bbox=dict(boxstyle='round,pad=0.4', facecolor='#0d0d2a', edgecolor='#3333aa', alpha=0.92),
    )
    key_hint = fig.text(
        0.5, 0.915,
        '[Space] VR ON/OFF    [c] T-포즈 설정    [h] 홈 복귀    [q] 종료',
        ha='center', va='top', fontsize=8, color='#8888bb',
    )

    # 하단 상태바 텍스트
    bottom_status = fig.text(
        0.5, 0.01, '', ha='center', va='bottom',
        fontsize=8, color='#00ee88', fontfamily='monospace',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='#050f05', edgecolor='#004422', alpha=0.95),
    )

    while not emergency_stop:
        elapsed = time.time() - start_time

        # ── VR 패널 ──────────────────────────────────────────
        ax_vr.cla()
        _style_3d_ax(ax_vr, 'VR Live Streaming')

        for side in ['L', 'R']:
            pts = np.array(viz_vr_data[side]['pts'])
            ids = viz_vr_data[side]['ids']
            clr = _ARM_COLOR[side]

            # 선분
            ax_vr.plot(pts[:,0], pts[:,1], pts[:,2],
                       '-o', color=clr['line'], linewidth=3, markersize=5, alpha=0.9)
            # 관절 색상 + Bone ID 레이블
            for i, (pt, bid, jc) in enumerate(
                    zip(pts, ids, clr['joints'] + [clr['joints'][-1]])):
                ax_vr.scatter([pt[0]], [pt[1]], [pt[2]], color=jc, s=40, zorder=5)
                if bid > 0:
                    ax_vr.text(pt[0]+0.5, pt[1]+0.5, pt[2]+0.5,
                               str(bid), color=clr['line'], fontsize=7, alpha=0.9)

        # ── Robot 패널 ───────────────────────────────────────
        ax_robot.cla()
        _style_3d_ax(ax_robot, 'Robot Arm Real-time Mapping')

        # 어깨 원점 마커
        ax_robot.scatter([0], [0], [0], color='#ffcc00', s=80, marker='D', zorder=6)

        for side in ['L', 'R']:
            pts = np.array(viz_data[side])
            clr = _ARM_COLOR[side]

            # 뼈대 선분
            ax_robot.plot(pts[:,0], pts[:,1], pts[:,2],
                          '-', color=clr['line'], linewidth=4, alpha=0.85)
            # 관절 구슬
            for i, (pt, jc) in enumerate(zip(pts, clr['joints'])):
                size = 90 if i == 0 else (60 if i < 3 else 50)
                ax_robot.scatter([pt[0]], [pt[1]], [pt[2]], color=jc, s=size, zorder=5)

            # 손끝 화살표 (방향 표시)
            if len(pts) >= 2:
                tip = pts[-1];  prev = pts[-2]
                direction = tip - prev
                if np.linalg.norm(direction) > 0.1:
                    d = direction / np.linalg.norm(direction) * 5
                    ax_robot.quiver(tip[0], tip[1], tip[2],
                                    d[0], d[1], d[2],
                                    color=clr['line'], linewidth=2, alpha=0.7)

        # ── 상단 상태 텍스트 ─────────────────────────────────
        vr_on   = "▶ VR 제어중" if is_running else "⏸ 대기중"
        motor   = "✓ 모터연결" if (dxl is not None) else "✗ 모터연결없음"
        tset_l  = status_data.get('tpose_L', False)
        tset_r  = status_data.get('tpose_R', False)
        calib   = ("✓ L/R 캘리브완료" if (tset_l and tset_r)
                   else ("✓ L캘리브완료" if tset_l
                   else ("✓ R캘리브완료" if tset_r
                   else "⚠ [c]로 캘리브레이션 후")))
        wall_l  = status_data.get('wall_L')
        wall_r  = status_data.get('wall_R')
        wall_txt = ""
        if wall_l: wall_txt += f" 🚨L:{wall_l}"
        if wall_r: wall_txt += f" 🚨R:{wall_r}"

        top_status.set_text(
            f"t={elapsed:.1f}s   {calib}  |  {motor}  |  {vr_on}{wall_txt}"
        )

        # ── 하단 상태바 ──────────────────────────────────────
        lv = status_data.get('L_vr')
        rv = status_data.get('R_vr')
        lr = status_data.get('L_robot')
        rr = status_data.get('R_robot')

        def _vr_str(side_label, d):
            if d is None:
                return f"[{side_label}-VR] Sh(0,0,0) El(0) Wr(0,0)"
            sp, sy, sr = d['s_pitch'], d['s_yaw'], d['s_roll']
            el = d['elbow'];  wp, wy = d['w_pitch'], d['w_yaw']
            return (f"[{side_label}-VR] "
                    f"Sh({sp:.0f},{sy:.0f},{sr:.0f}) "
                    f"El({el:.0f}) "
                    f"Wr({wp:.0f},{wy:.0f})")

        def _robot_str(side_label, d):
            if d is None:
                return f"[{side_label}-Robot] 데이터 없음"
            return (f"[{side_label}-Robot] "
                    f"J1:{d['J1']:+.1f} J2:{d['J2']:+.1f} J3:{d['J3']:+.1f} "
                    f"J4:{d['J4']:+.1f} J5:{d['J5']:+.1f} J6:{d['J6']:+.1f}")

        bottom_lines = [
            _vr_str('L', lv),
            _robot_str('L', lr),
            _vr_str('R', rv),
            _robot_str('R', rr),
        ]
        bottom_status.set_text('\n'.join(bottom_lines))

        plt.draw()
        plt.pause(0.04)   # ≈25 Hz 갱신


# ════════════════════════════════════════════════════════════════════════════
#  ⑦ 메인 진입점
# ════════════════════════════════════════════════════════════════════════════

def main():
    global is_running, emergency_stop, reset_tpose_flag, _dxl_ref

    os.system('clear' if os.name != 'nt' else 'cls')
    print(f"{C_CYAN}{'═'*65}{C_END}")
    print(f"{C_BOLD} 🦾 DUAL ARM VR REAL-TIME CONTROLLER {C_END} (방어막 + 3D 시각화)")
    print(f"{C_CYAN}{'═'*65}{C_END}")
    print(f"  {C_YELLOW}[Space]{C_END} 수신 시작 / 일시정지")
    print(f"  {C_YELLOW}[c]{C_END}     현재 자세를 T-Pose 영점으로 캘리브레이션")
    print(f"  {C_YELLOW}[h]{C_END}     안전 홈 위치로 복귀")
    print(f"  {C_YELLOW}[q]{C_END}     종료 (모터 토크 해제)")
    print(f"{C_CYAN}{'─'*65}{C_END}\n")

    dxl = DualArmDxl(DEVICE_PORT) if DXL_OK else None
    _dxl_ref = dxl   # keyboard 스레드에서 접근할 수 있도록 전역 참조 저장

    # 백그라운드 스레드 시작
    threading.Thread(target=udp_receive_loop,             daemon=True).start()
    threading.Thread(target=control_loop, args=(dxl,),    daemon=True).start()
    threading.Thread(target=keyboard_input_loop,          daemon=True).start()

    try:
        # ★ matplotlib은 메인 스레드에서만 실행 가능
        run_visualization(dxl)
    except KeyboardInterrupt:
        pass
    finally:
        emergency_stop = True
        if dxl:
            dxl.close()
        plt.close('all')
        print(f"\n\n{C_CYAN}[시스템] 안전하게 프로그램을 종료합니다.{C_END}")


if __name__ == '__main__':
    main()
