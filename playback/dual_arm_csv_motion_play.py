#!/usr/bin/env python3
"""
양팔 동시 VR 녹화 모션 재생기
==============================
기준 파일: vr_dual_arm_control2.py
  - JOINT_LIMITS_L / JOINT_LIMITS_R  → 그대로 사용
  - AXIS_L / AXIS_R                  → 그대로 사용
  - DualArmDxl (write_arms, go_home) → 구조 유지
  - check_virtual_wall_left/right    → 그대로 사용
  - Time-based Profile (45ms/15ms)   → 그대로 사용
  - Unwrap (짐벌락 방지)              → right_arm_motion_player_up.py 동일 로직

왼팔  BoneIndex: 10 (upper) / 11 (lower) / 19 (wrist) → 모터 ID 11~17
오른팔 BoneIndex: 15 (upper) / 16 (lower) / 45 (wrist) → 모터 ID 21~27

실행 방법:
  python3 dual_arm_csv_motion_play.py --port /dev/ttyUSB0
  python3 dual_arm_csv_motion_play.py --simulate
  python3 dual_arm_csv_motion_play.py --port /dev/ttyUSB0 --speed 0.5
  python3 dual_arm_csv_motion_play.py --port /dev/ttyUSB0 --csv /path/to/file.csv

키보드:
  [Space]  ▶ 재생 / ⏸ 일시정지
  [r]      ⏮ 처음부터 다시
  [n]      다음 프레임 (+1)
  [b]      이전 프레임 (-1)
  [h]      홈 포지션 복귀 (양팔 동시)
  [t]      모터 온도 확인 (14개)
  [i]      현재 프레임 각도 출력
  [q]      종료
"""

import os, sys, time, math, threading, argparse
import numpy as np
import pandas as pd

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

# ── 키 입력 ───────────────────────────────────────────────────────────────────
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
#  ① 설정 상수 — vr_dual_arm_control2.py 원본 그대로
# ════════════════════════════════════════════════════════════════════════════

CSV_FILENAME = 'BodyTrackingLog_20260331_183245.csv'

DEVICE_PORT   = '/dev/ttyUSB0'
BAUDRATE      = 1_000_000
PROTOCOL      = 2.0

# ── Dynamixel 레지스터 주소 ──────────────────────────────────────────────────
ADDR_DRIVE_MODE  = 10
ADDR_OP_MODE     = 11
ADDR_TORQUE      = 64
ADDR_PROFILE_ACC = 108
ADDR_PROFILE_VEL = 112
ADDR_GOAL_POS    = 116
ADDR_PRES_POS    = 132
ADDR_TEMP        = 146

TICKS  = 4096
CENTER = 2048

# ── Time-based Profile ───────────────────────────────────────────────────────
PLAY_TIME     = 45    # ms
PLAY_ACC_TIME = 15    # ms

# ── 뼈대 ID ─────────────────────────────────────────────────────────────────
BONE_IDS_L = {'upper': 10, 'lower': 11, 'wrist': 19}
BONE_IDS_R = {'upper': 15, 'lower': 16, 'wrist': 45}

# ── 모터 ID ──────────────────────────────────────────────────────────────────
MOTOR_IDS_L = {'J1':11, 'J2':12, 'J3':13, 'J4':14, 'J5':15, 'J6':16, 'JG':17}
MOTOR_IDS_R = {'J1':21, 'J2':22, 'J3':23, 'J4':24, 'J5':25, 'J6':26, 'JG':27}

# ── 관절 한계 및 홈 (Min, Max, Home) — vr_dual_arm_control2.py 원본 그대로 ──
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
    'J3': (  -432.81,  207.46,  -181.12),
    'J4': (  -36.58,  116.65,   90.79),
    'J5': (   56.58,  272.92,  177.19),
    'J6': ( -339.47,  -17.10, -178.95),
    'JG': (  -70.00,   55.00,  -20.00),
}

# ── 축 매핑 — vr_dual_arm_control2.py 원본 그대로 ────────────────────────────
AXIS_L = {
    'J1': ('s_yaw',   +1, 1.0),
    'J2': ('s_pitch', +1, 1.0),
    'J3': ('elbow',   -1, 1.0),
    'J4': ('s_roll',  +1, 1.0),
    'J5': ('w_pitch', +1, 1.0),
    'J6': ('w_yaw',   +1, 1.0),
}

AXIS_R = {
    'J1': ('s_yaw',   +1, 1.0),
    'J2': ('s_pitch', +1, 1.0),
    'J3': ('elbow',   +1, 1.0),
    'J4': ('s_roll',  -1, 1.0),  # 오른팔 물리 역방향 보정
    'J5': ('w_pitch', -1, 1.0),
    'J6': ('w_yaw',   -1, 1.0),
}

# ── 온도 보호 ─────────────────────────────────────────────────────────────────
TEMP_WARN = 60
TEMP_STOP = 70

# ── UI 색상 ──────────────────────────────────────────────────────────────────
C_END    = "\033[0m"
C_BOLD   = "\033[1m"
C_RED    = "\033[91m"
C_GREEN  = "\033[92m"
C_YELLOW = "\033[93m"
C_CYAN   = "\033[96m"
C_PURP   = "\033[95m"


# ════════════════════════════════════════════════════════════════════════════
#  ② 수학 함수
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

def deg2tick(deg):
    t = CENTER + round((deg / 360.0) * TICKS)
    return t & 0xFFFFFFFF if t < 0 else t

def tick2deg(tick):
    if tick > 0x7FFFFFFF: tick -= 0x100000000
    return (tick - CENTER) / TICKS * 360.0

def clamp(v, mn, mx): return max(mn, min(mx, v))


# ════════════════════════════════════════════════════════════════════════════
#  ③ 가상 방어막 — vr_dual_arm_control2.py 원본 그대로
# ════════════════════════════════════════════════════════════════════════════

L1 = 18.5
L2 = 12.4
L3 = 19.0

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


def check_virtual_wall_left(j1_deg, j2_deg, j3_deg, j5_deg):
    math_j1 = j1_deg - JOINT_LIMITS_L['J1'][2]
    math_j2 = j2_deg - JOINT_LIMITS_L['J2'][2]
    math_j3 = j3_deg - JOINT_LIMITS_L['J3'][2]
    math_j5 = j5_deg - JOINT_LIMITS_L['J5'][2]
    r1, r2, r3, r5 = map(math.radians, [math_j1, math_j2, math_j3, math_j5])

    elbow_x, elbow_z = L1*math.sin(r2), -L1*math.cos(r2)
    wrist_x, wrist_z = elbow_x+L2*math.sin(r2+r3), elbow_z-L2*math.cos(r2+r3)
    end_x,   end_z   = wrist_x+L3*math.sin(r2+r3+r5), wrist_z-L3*math.cos(r2+r3+r5)

    for name, x, y, z in [
        ("팔꿈치(L)", elbow_x*math.cos(r1), elbow_x*math.sin(r1), elbow_z),
        ("손목(L)",   wrist_x*math.cos(r1), wrist_x*math.sin(r1), wrist_z),
        ("손끝(L)",   end_x  *math.cos(r1), end_x  *math.sin(r1), end_z),
    ]:
        if WALL_Y_MIN_L < y < WALL_Y_MAX_L and WALL_Z_BOT_L < z < WALL_Z_TOP_L and WALL_X_BACK_L < x < WALL_X_FRONT_L:
            return f"{name} 몸체 충돌"
    return None


def check_virtual_wall_right(j1_deg, j2_deg, j3_deg, j5_deg):
    math_j1 = j1_deg - JOINT_LIMITS_R['J1'][2]
    math_j2 = j2_deg - JOINT_LIMITS_R['J2'][2]
    math_j3 = j3_deg - JOINT_LIMITS_R['J3'][2]
    math_j5 = j5_deg - JOINT_LIMITS_R['J5'][2]
    r1, r2, r3, r5 = map(math.radians, [math_j1, math_j2, math_j3, math_j5])

    elbow_x, elbow_z = L1*math.sin(r2), -L1*math.cos(r2)
    wrist_x, wrist_z = elbow_x+L2*math.sin(r2+r3), elbow_z-L2*math.cos(r2+r3)
    end_x,   end_z   = wrist_x+L3*math.sin(r2+r3+r5), wrist_z-L3*math.cos(r2+r3+r5)

    for name, x, y, z in [
        ("팔꿈치(R)", elbow_x*math.cos(r1), elbow_x*math.sin(r1), elbow_z),
        ("손목(R)",   wrist_x*math.cos(r1), wrist_x*math.sin(r1), wrist_z),
        ("손끝(R)",   end_x  *math.cos(r1), end_x  *math.sin(r1), end_z),
    ]:
        if WALL_Y_MIN_R < y < WALL_Y_MAX_R and WALL_Z_BOT_R < z < WALL_Z_TOP_R and WALL_X_BACK_R < x < WALL_X_FRONT_R:
            return f"{name} 몸체 충돌"
    return None


# ════════════════════════════════════════════════════════════════════════════
#  ④ CSV 로드 — 양팔 동시 파싱 + Unwrap(짐벌락 방지)
# ════════════════════════════════════════════════════════════════════════════

def _extract_euler(fd, u_id, l_id, w_id):
    """뼈대 dict → VR 각도 dict. 해당 뼈대 없으면 None."""
    if not {u_id, l_id, w_id}.issubset(fd.keys()):
        return None
    pu, qu = fd[u_id]['pos'], fd[u_id]['quat']
    pl, ql = fd[l_id]['pos'], fd[l_id]['quat']
    pw, qw = fd[w_id]['pos'], fd[w_id]['quat']
    s_roll, s_pitch, s_yaw = mat_to_euler(quat_to_mat(*qu))
    _, w_pitch, w_yaw = mat_to_euler(np.dot(quat_to_mat(*ql).T, quat_to_mat(*qw)))
    return {
        's_roll':  s_roll,  's_pitch': s_pitch, 's_yaw': s_yaw,
        'elbow':   vec_angle(pl - pu, pw - pl),
        'w_pitch': w_pitch, 'w_yaw':   w_yaw,
    }


def _unwrap(current_vr, last_vr):
    """±180도 급변(짐벌락 플립) 보정 — right_arm_motion_player_up.py 동일."""
    if last_vr is None:
        return
    for key in current_vr:
        if key == 'elbow': continue
        diff = current_vr[key] - last_vr[key]
        if diff > 180:    current_vr[key] -= 360
        elif diff < -180: current_vr[key] += 360


def _vr_to_robot(vr, tpose, axis_map, joint_limits):
    """VR 각도 → 로봇 각도 (vr_dual_arm_control2.py calculate_robot_angles 동일 공식)."""
    robot = {}
    for jkey, (var, sign, scale) in axis_map.items():
        deg = joint_limits[jkey][2] + sign * scale * (vr[var] - tpose[var])
        robot[jkey] = clamp(deg, joint_limits[jkey][0], joint_limits[jkey][1])
    robot['JG'] = clamp(joint_limits['JG'][2],
                        joint_limits['JG'][0], joint_limits['JG'][1])
    return robot


def load_dual_arm_motion(csv_path: str) -> list:
    """
    CSV → 양팔 동기화 프레임 목록.
    프레임 구조:
      {'time': float,
       'left':  {'vr': {...}, 'robot': {...}} or None,
       'right': {'vr': {...}, 'robot': {...}} or None}
    """
    print(f"{C_CYAN}[로딩] CSV 파싱 및 양팔 모션 변환 중...{C_END}")
    df = pd.read_csv(csv_path)
    timestamps = sorted(df['Time'].unique())

    frames = []
    tpose_L = tpose_R   = None
    last_vr_L = last_vr_R = None
    clamp_cnt = {'L': {k: 0 for k in JOINT_LIMITS_L},
                 'R': {k: 0 for k in JOINT_LIMITS_R}}
    total = 0

    for ts in timestamps:
        rows = df[df['Time'] == ts]
        fd = {
            int(r['BoneIndex']): {
                'pos':  np.array([r['PosX'], r['PosY'], r['PosZ']]),
                'quat': [r['RotX'], r['RotY'], r['RotZ'], r['RotW']],
            }
            for _, r in rows.iterrows()
        }

        vr_L = _extract_euler(fd,
            BONE_IDS_L['upper'], BONE_IDS_L['lower'], BONE_IDS_L['wrist'])
        vr_R = _extract_euler(fd,
            BONE_IDS_R['upper'], BONE_IDS_R['lower'], BONE_IDS_R['wrist'])

        if vr_L is None and vr_R is None:
            continue

        # ── Unwrap (짐벌락 방지) ─────────────────────────────────────────
        if vr_L is not None:
            _unwrap(vr_L, last_vr_L)
            last_vr_L = dict(vr_L)
        if vr_R is not None:
            _unwrap(vr_R, last_vr_R)
            last_vr_R = dict(vr_R)

        # ── T-포즈 첫 프레임 저장 ────────────────────────────────────────
        if tpose_L is None and vr_L is not None: tpose_L = dict(vr_L)
        if tpose_R is None and vr_R is not None: tpose_R = dict(vr_R)

        total += 1
        left_data = right_data = None

        if vr_L is not None and tpose_L is not None:
            robot_L = _vr_to_robot(vr_L, tpose_L, AXIS_L, JOINT_LIMITS_L)
            for jkey, (var, sign, scale) in AXIS_L.items():
                raw = JOINT_LIMITS_L[jkey][2] + sign * scale * (vr_L[var] - tpose_L[var])
                if abs(raw - robot_L[jkey]) > 0.01:
                    clamp_cnt['L'][jkey] += 1
            left_data = {'vr': vr_L, 'robot': robot_L}

        if vr_R is not None and tpose_R is not None:
            robot_R = _vr_to_robot(vr_R, tpose_R, AXIS_R, JOINT_LIMITS_R)
            for jkey, (var, sign, scale) in AXIS_R.items():
                raw = JOINT_LIMITS_R[jkey][2] + sign * scale * (vr_R[var] - tpose_R[var])
                if abs(raw - robot_R[jkey]) > 0.01:
                    clamp_cnt['R'][jkey] += 1
            right_data = {'vr': vr_R, 'robot': robot_R}

        frames.append({'time': ts, 'left': left_data, 'right': right_data})

    # ── 클램프 통계 ──────────────────────────────────────────────────────
    if total > 0:
        print(f"\n{C_YELLOW}[클램프 통계]{C_END} ({total}프레임 기준)")
        for side, label in [('L', '왼팔'), ('R', '오른팔')]:
            parts = [f"{k}:{v}({v/total*100:.0f}%)"
                     for k, v in clamp_cnt[side].items() if v > 0]
            print(f"  {label}: {', '.join(parts) if parts else '없음'}")

    return frames


# ════════════════════════════════════════════════════════════════════════════
#  ⑤ Dynamixel — vr_dual_arm_control2.py DualArmDxl 구조 기반
# ════════════════════════════════════════════════════════════════════════════

class DualArmDxl:
    """양팔 14개 모터 — Time-based Profile + GroupSyncWrite."""

    def __init__(self, port: str):
        self.ph = PortHandler(port)
        self.pk = PacketHandler(PROTOCOL)
        if not self.ph.openPort() or not self.ph.setBaudRate(BAUDRATE):
            raise IOError(f"포트 연결 실패: {port}")
        print(f"{C_CYAN}[DXL]{C_END} 14개 모터 연결 성공: {port}")
        self._init_motors()

    def _init_motors(self):
        print(f"{C_YELLOW}[DXL] Time-based Profile 모터 설정 중...{C_END}")
        all_ids = list(MOTOR_IDS_L.values()) + list(MOTOR_IDS_R.values())
        for mid in all_ids:
            self.pk.write1ByteTxRx(self.ph, mid, ADDR_TORQUE,     0)
            self.pk.write1ByteTxRx(self.ph, mid, ADDR_OP_MODE,    4)  # 확장 위치 제어
            self.pk.write1ByteTxRx(self.ph, mid, ADDR_DRIVE_MODE, 4)  # Time-based Profile
            self.pk.write1ByteTxRx(self.ph, mid, ADDR_TORQUE,     1)
        self._gsw = GroupSyncWrite(self.ph, self.pk, ADDR_GOAL_POS, 4)
        self.set_time_profile(PLAY_TIME, PLAY_ACC_TIME)
        print(f"{C_GREEN}[DXL] 초기화 완료 (Mode4 / Time-based {PLAY_TIME}ms){C_END}")

    def set_time_profile(self, ms_time: int, ms_acc: int):
        all_ids = list(MOTOR_IDS_L.values()) + list(MOTOR_IDS_R.values())
        for mid in all_ids:
            self.pk.write4ByteTxRx(self.ph, mid, ADDR_PROFILE_VEL, ms_time)
            self.pk.write4ByteTxRx(self.ph, mid, ADDR_PROFILE_ACC, ms_acc)

    def write_arms(self, angles_L: dict | None, angles_R: dict | None):
        """양팔 각도를 GroupSyncWrite로 동시 전송."""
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

    def read_temp(self, motor_ids: dict, key: str) -> int | None:
        mid = motor_ids[key]
        v, r, _ = self.pk.read1ByteTxRx(self.ph, mid, ADDR_TEMP)
        return v if r == COMM_SUCCESS else None

    def go_home(self):
        """홈 포지션으로 부드럽게 이동 (2000ms Time-based)."""
        print(f"\n{C_CYAN}🏠 홈 위치로 이동 중...{C_END}")
        homes_L = {k: clamp(v[2], v[0], v[1]) for k, v in JOINT_LIMITS_L.items()}
        homes_R = {k: clamp(v[2], v[0], v[1]) for k, v in JOINT_LIMITS_R.items()}
        self.set_time_profile(2000, 500)
        self.write_arms(homes_L, homes_R)
        time.sleep(2.1)
        self.set_time_profile(PLAY_TIME, PLAY_ACC_TIME)
        print(f"{C_GREEN}[홈] 완료{C_END}")

    def close(self):
        if self.ph.is_open:
            print(f"\n{C_CYAN}[DXL] 모터 토크 해제 중...{C_END}")
            for mid in list(MOTOR_IDS_L.values()) + list(MOTOR_IDS_R.values()):
                self.pk.write1ByteTxRx(self.ph, mid, ADDR_TORQUE, 0)
            self.ph.closePort()
            print(f"{C_GREEN}[DXL] 포트 안전 종료{C_END}")


# ════════════════════════════════════════════════════════════════════════════
#  ⑥ 양팔 모션 플레이어
# ════════════════════════════════════════════════════════════════════════════

class DualPlayer:
    def __init__(self, frames: list, dxl: DualArmDxl | None, speed: float = 1.0):
        self.frames = frames
        self.dxl    = dxl
        self.speed  = speed
        self.total  = len(frames)
        self._idx   = 0
        self._play  = False
        self._stop  = False
        self._lock  = threading.Lock()

    @property
    def idx(self):
        with self._lock: return self._idx

    @property
    def playing(self):
        with self._lock: return self._play

    def toggle(self):
        with self._lock:
            if self._play:
                self._play = False
                print(f"\n{C_YELLOW}⏸  일시정지 ({self._idx+1}/{self.total}){C_END}")
                return
            is_first = (self._idx == 0)

        # 첫 프레임이면 시작 위치로 먼저 이동
        if is_first and self.dxl is not None:
            f0 = self.frames[0]
            l0 = f0['left']['robot']  if f0['left']  is not None else None
            r0 = f0['right']['robot'] if f0['right'] is not None else None
            print(f"\n{C_CYAN}[안내] 시작 위치로 이동 중...{C_END}")
            self.dxl.set_time_profile(2000, 500)
            self.dxl.write_arms(l0, r0)
            time.sleep(2.1)
            self.dxl.set_time_profile(PLAY_TIME, PLAY_ACC_TIME)

        with self._lock:
            self._play = True
        threading.Thread(target=self._loop, daemon=True).start()
        print(f"\n{C_GREEN}▶  재생 ({self.idx+1}/{self.total})  ×{self.speed}배속{C_END}")

    def pause(self):
        with self._lock: self._play = False

    def rewind(self):
        with self._lock:
            self._play = False
            self._idx  = 0
        time.sleep(0.05)
        print(f"\n{C_CYAN}⏮  처음 프레임으로 되감기{C_END}")

    def step(self, d: int):
        with self._lock:
            self._play = False
            self._idx  = max(0, min(self.total - 1, self._idx + d))
        f = self.frames[self._idx]
        if self.dxl:
            l = f['left']['robot']  if f['left']  is not None else None
            r = f['right']['robot'] if f['right'] is not None else None
            self.dxl.write_arms(l, r)
        self._print_frame(f)

    def emergency(self):
        with self._lock:
            self._play = False
            self._stop = True
        if self.dxl: self.dxl.close()
        print(f"\n{C_RED}🔥 긴급 정지{C_END}")

    def _loop(self):
        while True:
            with self._lock:
                if not self._play or self._stop: return
                idx = self._idx

            if idx >= self.total:
                with self._lock:
                    self._play = False
                    self._idx  = 0
                print(f"\n{C_GREEN}⏹  재생 완료 → 처음으로 복귀{C_END}")
                return

            f      = self.frames[idx]
            l_data = f['left']
            r_data = f['right']
            safe_L = safe_R = None

            # ── 왼팔 방어막 검사 ────────────────────────────────────────────
            if l_data is not None:
                rb = l_data['robot']
                wall_L = check_virtual_wall_left(
                    rb.get('J1', JOINT_LIMITS_L['J1'][2]),
                    rb.get('J2', JOINT_LIMITS_L['J2'][2]),
                    rb.get('J3', JOINT_LIMITS_L['J3'][2]),
                    rb.get('J5', JOINT_LIMITS_L['J5'][2]),
                )
                if wall_L:
                    sys.stdout.write(
                        f"\r{C_RED}🚨 [왼팔 방어막] {wall_L} — 스킵!{C_END}                    \n"
                    )
                    sys.stdout.flush()
                else:
                    safe_L = rb

            # ── 오른팔 방어막 검사 ──────────────────────────────────────────
            if r_data is not None:
                rb = r_data['robot']
                wall_R = check_virtual_wall_right(
                    rb.get('J1', JOINT_LIMITS_R['J1'][2]),
                    rb.get('J2', JOINT_LIMITS_R['J2'][2]),
                    rb.get('J3', JOINT_LIMITS_R['J3'][2]),
                    rb.get('J5', JOINT_LIMITS_R['J5'][2]),
                )
                if wall_R:
                    sys.stdout.write(
                        f"\r{C_RED}🚨 [오른팔 방어막] {wall_R} — 스킵!{C_END}                   \n"
                    )
                    sys.stdout.flush()
                else:
                    safe_R = rb

            # ── GroupSyncWrite 동시 전송 ────────────────────────────────────
            if self.dxl is not None and not self._stop:
                if safe_L is not None or safe_R is not None:
                    self.dxl.write_arms(safe_L, safe_R)

            # ── 진행 표시 ───────────────────────────────────────────────────
            pct = (idx + 1) / self.total
            bar = "█" * int(pct * 28) + "░" * (28 - int(pct * 28))
            l_str = r_str = ""
            if l_data and l_data['robot']:
                rb = l_data['robot']
                l_str = f" L[J1:{rb['J1']:+5.1f} J2:{rb['J2']:+5.1f} J3:{rb['J3']:+5.1f}]"
            if r_data and r_data['robot']:
                rb = r_data['robot']
                r_str = f" R[J1:{rb['J1']:+5.1f} J2:{rb['J2']:+5.1f} J3:{rb['J3']:+5.1f}]"
            sys.stdout.write(
                f"\r [{bar}] {C_BOLD}{idx+1:4d}/{self.total}{C_END}"
                f" t={f['time']:6.2f}s{l_str}{r_str}      "
            )
            sys.stdout.flush()

            # ── 다음 프레임 간격 ────────────────────────────────────────────
            if idx + 1 < self.total:
                dt = (self.frames[idx+1]['time'] - f['time']) / self.speed
                dt = max(0.008, dt)
            else:
                dt = 0.05

            with self._lock:
                if self._play: self._idx += 1
            time.sleep(dt)

    def _print_frame(self, f: dict):
        print(f"\n  t={f['time']:.3f}s  ({self.idx+1}/{self.total})")
        l = f['left']
        if l:
            vr, rb = l['vr'], l['robot']
            print(f"  {C_CYAN}[왼팔 VR ]{C_END}"
                  f" Sh(R{vr['s_roll']:+6.1f} P{vr['s_pitch']:+6.1f} Y{vr['s_yaw']:+6.1f})"
                  f" El({vr['elbow']:5.1f}) Wr(P{vr['w_pitch']:+6.1f} Y{vr['w_yaw']:+6.1f})")
            print(f"  {C_CYAN}[왼팔 ROB]{C_END}"
                  f" J1:{rb['J1']:+6.1f} J2:{rb['J2']:+6.1f} J3:{rb['J3']:+6.1f}"
                  f" J4:{rb['J4']:+6.1f} J5:{rb['J5']:+6.1f} J6:{rb['J6']:+6.1f}")
        r = f['right']
        if r:
            vr, rb = r['vr'], r['robot']
            print(f"  {C_RED}[오른팔VR]{C_END}"
                  f" Sh(R{vr['s_roll']:+6.1f} P{vr['s_pitch']:+6.1f} Y{vr['s_yaw']:+6.1f})"
                  f" El({vr['elbow']:5.1f}) Wr(P{vr['w_pitch']:+6.1f} Y{vr['w_yaw']:+6.1f})")
            print(f"  {C_RED}[오른팔ROB]{C_END}"
                  f" J1:{rb['J1']:+6.1f} J2:{rb['J2']:+6.1f} J3:{rb['J3']:+6.1f}"
                  f" J4:{rb['J4']:+6.1f} J5:{rb['J5']:+6.1f} J6:{rb['J6']:+6.1f}")

    def print_info(self):
        self._print_frame(self.frames[self.idx])

    def print_temps(self):
        if not self.dxl:
            print(f"\n{C_YELLOW}[시뮬] 온도 없음{C_END}"); return
        print(f"\n{C_BOLD}[🌡  온도 현황]{C_END}")
        for label, motor_ids in [('왼팔', MOTOR_IDS_L), ('오른팔', MOTOR_IDS_R)]:
            print(f"  {label}:", end="")
            for k in motor_ids:
                t = self.dxl.read_temp(motor_ids, k)
                if t is None:
                    print(f"  {k}:??℃", end="")
                    continue
                color = C_RED if t >= TEMP_STOP else (C_YELLOW if t >= TEMP_WARN else C_GREEN)
                print(f"  {k}:{color}{t}℃{C_END}", end="")
            print()


# ════════════════════════════════════════════════════════════════════════════
#  ⑦ 온도 모니터 스레드
# ════════════════════════════════════════════════════════════════════════════

def temp_monitor(player: DualPlayer, dxl: DualArmDxl):
    while not player._stop:
        time.sleep(3.0)
        for label, motor_ids in [('왼팔', MOTOR_IDS_L), ('오른팔', MOTOR_IDS_R)]:
            for k in motor_ids:
                t = dxl.read_temp(motor_ids, k)
                if t is None: continue
                if t >= TEMP_STOP:
                    print(f"\n{C_RED}🔥 [{label}] ID{motor_ids[k]} ({k}) {t}℃ 한계 초과!{C_END}")
                    player.emergency()
                    return
                elif t >= TEMP_WARN:
                    print(f"\n{C_YELLOW}⚠️  [{label}] ID{motor_ids[k]} ({k}) {t}℃ 경고{C_END}")


# ════════════════════════════════════════════════════════════════════════════
#  ⑧ 메인
# ════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description='양팔 동시 VR 모션 재생기')
    parser.add_argument('--port',     default=DEVICE_PORT)
    parser.add_argument('--simulate', action='store_true', help='모터 없이 실행')
    parser.add_argument('--speed',    default=1.0, type=float, help='재생 배속 (기본 1.0)')
    parser.add_argument('--csv',      default=None, help='CSV 경로 직접 지정')
    args = parser.parse_args()

    if args.csv:
        csv_path = os.path.expanduser(args.csv)
    else:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        csv_path   = os.path.join(script_dir, CSV_FILENAME)

    if not os.path.exists(csv_path):
        print(f"{C_RED}[ERROR] CSV 파일 없음: {csv_path}{C_END}")
        sys.exit(1)

    frames = load_dual_arm_motion(csv_path)
    if not frames:
        print(f"{C_RED}[ERROR] 유효 프레임 없음 — BoneIndex 10/11/19 (왼팔), 15/16/45 (오른팔) 확인{C_END}")
        sys.exit(1)

    left_ok  = sum(1 for f in frames if f['left']  is not None)
    right_ok = sum(1 for f in frames if f['right'] is not None)
    dur = frames[-1]['time'] - frames[0]['time']

    dxl = None
    if not args.simulate:
        if not DXL_OK:
            print(f"{C_RED}[ERROR] pip3 install dynamixel-sdk{C_END}"); sys.exit(1)
        try:
            dxl = DualArmDxl(args.port)
        except IOError as e:
            print(f"{C_RED}[ERROR] {e}{C_END}")
            print("  → sudo chmod 666 /dev/ttyUSB0  또는  --simulate 사용")
            sys.exit(1)
    else:
        print(f"{C_YELLOW}[시뮬] 모터 없이 각도만 출력합니다.{C_END}")

    player = DualPlayer(frames, dxl, args.speed)

    if dxl:
        threading.Thread(target=temp_monitor, args=(player, dxl), daemon=True).start()

    os.system('clear' if os.name != 'nt' else 'cls')
    print(f"{C_PURP}{'═'*60}{C_END}")
    print(f"{C_BOLD}  🦾 DUAL ARM CSV MOTION PLAYER{C_END}")
    print(f"{C_PURP}{'═'*60}{C_END}")
    print(f"  파일   : {os.path.basename(csv_path)}")
    print(f"  프레임 : {len(frames)}  ({dur:.2f}s → ×{args.speed} = {dur/args.speed:.2f}s)")
    print(f"  왼팔 유효: {left_ok}프레임  |  오른팔 유효: {right_ok}프레임")
    port_display = args.port if dxl else f"{C_YELLOW}시뮬레이션{C_END}"
    print(f"  포트   : {port_display}")
    print(f"{C_PURP}{'─'*60}{C_END}")
    print(f"  {C_YELLOW}[Space]{C_END} ▶ 재생 / ⏸ 일시정지")
    print(f"  {C_YELLOW}[r]{C_END}     ⏮ 처음부터 다시")
    print(f"  {C_YELLOW}[n/b]{C_END}   다음/이전 프레임 (+1/-1)")
    print(f"  {C_YELLOW}[h]{C_END}     🏠 홈 포지션 복귀 (양팔 동시)")
    print(f"  {C_YELLOW}[t]{C_END}     🌡  온도 확인 (14개 모터)")
    print(f"  {C_YELLOW}[i]{C_END}     현재 프레임 각도 출력")
    print(f"  {C_YELLOW}[q]{C_END}     종료")
    print(f"{C_PURP}{'═'*60}{C_END}\n")

    try:
        while not player._stop:
            k = getch()
            if   k == ' ':           player.toggle()
            elif k in ('r', 'R'):    player.rewind()
            elif k in ('n', 'N'):    player.step(+1)
            elif k in ('b', 'B'):    player.step(-1)
            elif k in ('h', 'H'):
                player.pause()
                if dxl:
                    threading.Thread(target=dxl.go_home, daemon=True).start()
                else:
                    print(f"\n{C_YELLOW}[시뮬] 홈 이동{C_END}")
            elif k in ('t', 'T'):    player.print_temps()
            elif k in ('i', 'I'):    player.print_info()
            elif k in ('q', 'Q'):
                print(f"\n{C_CYAN}[종료]{C_END}"); break

    except KeyboardInterrupt:
        print(f"\n{C_CYAN}[Ctrl+C]{C_END}")
    finally:
        player.pause()
        if dxl: dxl.close()
        print(f"\n{C_CYAN}[시스템] 안전하게 프로그램을 종료합니다.{C_END}")


if __name__ == '__main__':
    main()
