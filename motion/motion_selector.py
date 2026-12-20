#!/usr/bin/env python3
"""
motion_selector.py
==================
★ CSV 파일 완전 미사용 ★  키프레임 직접 제어

모터 ID
  왼팔   J1=11  J2=12  J3=13  J4=14  J5=15  J6=16  JG=17
  오른팔  J1=21  J2=22  J3=23  J4=24  J5=25  J6=26  JG=27

관절 의미
  J1 = 어깨 좌우(yaw)     J2 = 어깨 앞뒤(pitch)
  J3 = 팔꿈치(elbow)      J4 = 어깨 롤(roll)
  J5 = 손목 위아래(pitch) J6 = 손목 회전(yaw)
  JG = 집게(gripper)

동작
  [1] 💪  이두컬 + 손목 회전   J3 굽힘/핌  +  J6 ±170° 교대 회전
  [2] 🤖  팔 정면 + 집게       J2 앞으로 들기  +  JG 폈다 접기 반복
  [3] 🏃  달리기 팔 동작       J3 90° 고정  +  J2 교차 앞뒤 스윙

실행
  python3 motion_selector.py              # 실제 모터
  python3 motion_selector.py --simulate   # 시뮬레이션
  python3 motion_selector.py --port /dev/ttyACM0
"""

import sys
for _b in ('pandas', 'pd', 'csv'):
    if _b in sys.modules: del sys.modules[_b]

import os, time, threading, argparse

try:
    from dynamixel_sdk import (
        PortHandler, PacketHandler,
        GroupSyncWrite,
        DXL_LOBYTE, DXL_HIBYTE, DXL_LOWORD, DXL_HIWORD,
    )
    DXL_OK = True
except ImportError:
    DXL_OK = False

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


# ════════════════════════════════════════════════════════════════
#  상수
# ════════════════════════════════════════════════════════════════
DEVICE_PORT   = '/dev/ttyACM0'
BAUDRATE      = 1_000_000
PROTOCOL      = 2.0

ADDR_DRIVE_MODE  = 10
ADDR_OP_MODE     = 11
ADDR_TORQUE      = 64
ADDR_PROFILE_ACC = 108
ADDR_PROFILE_VEL = 112
ADDR_GOAL_POS    = 116

TICKS  = 4096
CENTER = 2048
PLAY_TIME     = 45
PLAY_ACC_TIME = 15

# ── 모터 ID ──────────────────────────────────────────────────────
#   왼팔  : J1=11  J2=12  J3=13  J4=14  J5=15  J6=16  JG=17
#   오른팔 : J1=21  J2=22  J3=23  J4=24  J5=25  J6=26  JG=27
MOTOR_IDS_L = {'J1':11,'J2':12,'J3':13,'J4':14,'J5':15,'J6':16,'JG':17}
MOTOR_IDS_R = {'J1':21,'J2':22,'J3':23,'J4':24,'J5':25,'J6':26,'JG':27}

# ── 관절 한계 (Min, Max, Home) ────────────────────────────────────
JOINT_LIMITS_L = {
    'J1': (-484.01, -314.21, -361.76),
    'J2': (-324.84, -172.44, -176.75),   # 홈이 이미 뒤쪽 한계 근처
    'J3': (-358.07,   -1.32, -183.16),
    'J4': (-206.28,  -54.14, -177.54),
    'J5': (-273.25,  -56.51, -179.03),
    'J6': (-360.26,    0.09, -178.07),   # 손목 회전: ±170° 가능
    'JG': (-368.61, -254.18, -323.88),
}
JOINT_LIMITS_R = {
    'J1': (   29.14,  191.64,   66.09),
    'J2': ( -185.82,  -31.79, -181.67),  # 홈이 이미 뒤쪽 한계 근처
    'J3': ( -432.81,  207.46, -180.12),
    'J4': (  -36.58,  116.65,   90.79),
    'J5': (   56.58,  272.92,  177.19),
    'J6': ( -339.47,  -17.10, -178.95),  # 손목 회전: ±160° 가능
    'JG': (  -70.00,   55.00,  -20.00),
}

E="\033[0m"; B="\033[1m"; R="\033[91m"
G="\033[92m"; Y="\033[93m"; C="\033[96m"; P="\033[95m"


# ════════════════════════════════════════════════════════════════
#  유틸
# ════════════════════════════════════════════════════════════════
def deg2tick(deg: float) -> int:
    t = CENTER + round((deg / 360.0) * TICKS)
    return t & 0xFFFFFFFF if t < 0 else t

def clamp(v, mn, mx): return max(mn, min(mx, v))

def home_pose(side: str) -> dict:
    lim = JOINT_LIMITS_L if side == 'L' else JOINT_LIMITS_R
    return {j: lim[j][2] for j in lim}

def make_pose(side: str, **deltas) -> dict:
    """홈 기준 delta 적용 후 JOINT_LIMITS 클램프"""
    lim = JOINT_LIMITS_L if side == 'L' else JOINT_LIMITS_R
    p = home_pose(side)
    for j, d in deltas.items():
        raw = p[j] + d
        clamped = clamp(raw, lim[j][0], lim[j][1])
        if abs(raw - clamped) > 0.5:
            print(f"  {Y}[클램프] {side}.{j}: {raw:+.1f}° → {clamped:+.1f}°{E}")
        p[j] = clamped
    return p

def smooth(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)

def lerp_pose(p0: dict, p1: dict, alpha: float) -> dict:
    a = smooth(alpha)
    return {j: p0[j] + (p1[j] - p0[j]) * a for j in p0}


# ════════════════════════════════════════════════════════════════
#  Dynamixel 드라이버
# ════════════════════════════════════════════════════════════════
class DualArmDxl:
    def __init__(self, port: str):
        self.ph = PortHandler(port)
        self.pk = PacketHandler(PROTOCOL)
        if not self.ph.openPort() or not self.ph.setBaudRate(BAUDRATE):
            raise IOError(f"포트 연결 실패: {port}")
        print(f"{C}[DXL] 연결 성공: {port}{E}")
        self._last_ms = PLAY_TIME
        all_ids = list(MOTOR_IDS_L.values()) + list(MOTOR_IDS_R.values())
        for mid in all_ids:
            self.pk.write1ByteTxRx(self.ph, mid, ADDR_TORQUE,     0)
            self.pk.write1ByteTxRx(self.ph, mid, ADDR_OP_MODE,    4)
            self.pk.write1ByteTxRx(self.ph, mid, ADDR_DRIVE_MODE, 4)
            self.pk.write1ByteTxRx(self.ph, mid, ADDR_TORQUE,     1)
        self._gsw = GroupSyncWrite(self.ph, self.pk, ADDR_GOAL_POS, 4)
        self._set_profile(PLAY_TIME, PLAY_ACC_TIME)
        print(f"{G}[DXL] 초기화 완료 (Mode4 / Time-based {PLAY_TIME}ms){E}")

    def _set_profile(self, ms: int, acc: int):
        for mid in list(MOTOR_IDS_L.values()) + list(MOTOR_IDS_R.values()):
            self.pk.write4ByteTxRx(self.ph, mid, ADDR_PROFILE_VEL, ms)
            self.pk.write4ByteTxRx(self.ph, mid, ADDR_PROFILE_ACC, acc)
        self._last_ms = ms

    def write_arms(self, pL: dict, pR: dict, play_ms: int = None):
        if play_ms is not None and play_ms != self._last_ms:
            self._set_profile(play_ms, max(play_ms // 4, 8))
        self._gsw.clearParam()
        for ids, p in [(MOTOR_IDS_L, pL), (MOTOR_IDS_R, pR)]:
            for j, deg in (p or {}).items():
                t = deg2tick(deg)
                param = [DXL_LOBYTE(DXL_LOWORD(t)), DXL_HIBYTE(DXL_LOWORD(t)),
                         DXL_LOBYTE(DXL_HIWORD(t)), DXL_HIBYTE(DXL_HIWORD(t))]
                self._gsw.addParam(ids[j], param)
        self._gsw.txPacket()

    def go_home(self):
        print(f"\n{C}🏠 홈 위치로 이동 중...{E}")
        hL = {k: clamp(v[2], v[0], v[1]) for k, v in JOINT_LIMITS_L.items()}
        hR = {k: clamp(v[2], v[0], v[1]) for k, v in JOINT_LIMITS_R.items()}
        self._set_profile(2000, 500)
        self.write_arms(hL, hR)
        time.sleep(2.2)
        self._set_profile(PLAY_TIME, PLAY_ACC_TIME)
        print(f"{G}[홈] 완료{E}")

    def close(self):
        if self.ph.is_open:
            for mid in list(MOTOR_IDS_L.values()) + list(MOTOR_IDS_R.values()):
                self.pk.write1ByteTxRx(self.ph, mid, ADDR_TORQUE, 0)
            self.ph.closePort()
            print(f"{G}[DXL] 안전 종료{E}")


# ════════════════════════════════════════════════════════════════
#  모션 플레이어
# ════════════════════════════════════════════════════════════════
class MotionPlayer:
    FPS = 30

    def __init__(self, drv, simulate: bool = False):
        self.drv      = drv
        self.simulate = simulate
        self._stop_ev = threading.Event()
        self._thread  = None

    def stop(self):
        self._stop_ev.set()
        if self._thread: self._thread.join(timeout=1.0)
        self._stop_ev.clear()

    def play(self, keyframes: list, name: str = ""):
        """keyframes: [(pL, pR, duration_s, play_ms), ...]"""
        self.stop()
        def _run():
            print(f"\n{G}▶ {name} 실행 중...{E}")
            for i in range(len(keyframes) - 1):
                if self._stop_ev.is_set(): break
                pL0, pR0, _,   _   = keyframes[i]
                pL1, pR1, dur, pms = keyframes[i+1]
                n = max(int(dur * self.FPS), 1)
                for f in range(n):
                    if self._stop_ev.is_set(): break
                    t0    = time.perf_counter()
                    alpha = f / n
                    iL    = lerp_pose(pL0, pL1, alpha)
                    iR    = lerp_pose(pR0, pR1, alpha)
                    if self.simulate:
                        sys.stdout.write(
                            f"\r  [SIM] "
                            f"L J3(13)={iL['J3']:+6.1f} J6(16)={iL['J6']:+6.1f} JG(17)={iL['JG']:+6.1f} | "
                            f"R J3(23)={iR['J3']:+6.1f} J6(26)={iR['J6']:+6.1f} JG(27)={iR['JG']:+6.1f}   "
                        )
                        sys.stdout.flush()
                    else:
                        self.drv.write_arms(iL, iR, pms)
                    elapsed = time.perf_counter() - t0
                    time.sleep(max(0.0, 1 / self.FPS - elapsed))
            if self.simulate: print()
            if not self._stop_ev.is_set():
                print(f"\n{G}✅ {name} 완료{E}")
            print_menu()
        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()


# ════════════════════════════════════════════════════════════════
#  [1] 이두컬 + 손목 회전
# ════════════════════════════════════════════════════════════════
#  J3 팔꿈치 굽힘/핌 (이두컬) 과 J6 손목 회전을 동시에 수행
#
#  사용 모터:
#    J3(ID13/23) 팔꿈치:  굽힘(+90°) ↔ 핌(홈)
#    J6(ID16/26) 손목yaw: +170° ↔ -170° 교대 회전
#
#  범위 검증:
#    L J3 home=-183.16  +90°→-93.16   ✅ [min=-358.07 max=-1.32]
#    L J6 home=-178.07  +170°→-8.07   ✅ [min=-360.26 max=0.09]
#    L J6 home=-178.07  -170°→-348.07 ✅
#    R J3 home=-180.12  -90°→-270.12  ✅ [min=-432.81 max=207.46]
#    R J6 home=-178.95  +160°→-18.95  ✅ [min=-339.47 max=-17.10]
#    R J6 home=-178.95  -160°→-338.95 ✅
# ════════════════════════════════════════════════════════════════
def build_bicurl_wrist():
    HL = home_pose('L')
    HR = home_pose('R')

    # 이두컬 굽힘 + 손목 정방향(+)
    CURL_FWD_L = make_pose('L', J3=+90, J6=+170)
    CURL_FWD_R = make_pose('R', J3=-90, J6=+160)

    # 이두컬 핌 + 손목 역방향(-)
    EXT_BWD_L  = make_pose('L', J3=0,   J6=-170)
    EXT_BWD_R  = make_pose('R', J3=0,   J6=-160)

    # 이두컬 굽힘 + 손목 역방향
    CURL_BWD_L = make_pose('L', J3=+90, J6=-170)
    CURL_BWD_R = make_pose('R', J3=-90, J6=-160)

    # 이두컬 핌 + 손목 정방향
    EXT_FWD_L  = make_pose('L', J3=0,   J6=+170)
    EXT_FWD_R  = make_pose('R', J3=0,   J6=+160)

    C = 0.55   # 굽힘/핌 이동 시간 (s)
    M = 55     # play_ms

    return [
        (HL,          HR,          0.0, 80),   # 홈
        # 1세트: 굽히면서 정방향 → 펴면서 역방향
        (CURL_FWD_L,  CURL_FWD_R,  C,   M),
        (EXT_BWD_L,   EXT_BWD_R,   C,   M),
        # 2세트: 굽히면서 역방향 → 펴면서 정방향
        (CURL_BWD_L,  CURL_BWD_R,  C,   M),
        (EXT_FWD_L,   EXT_FWD_R,   C,   M),
        # 3세트
        (CURL_FWD_L,  CURL_FWD_R,  C,   M),
        (EXT_BWD_L,   EXT_BWD_R,   C,   M),
        # 4세트
        (CURL_BWD_L,  CURL_BWD_R,  C,   M),
        (EXT_FWD_L,   EXT_FWD_R,   C,   M),
        (HL,          HR,          1.8, 80),   # 홈 복귀
    ]


# ════════════════════════════════════════════════════════════════
#  [2] 팔 정면으로 들고 집게 폈다 접기
# ════════════════════════════════════════════════════════════════
#  J2 어깨 피치로 팔을 정면 수평으로 들고,
#  J3 약간 굽혀 자세 유지, JG 집게만 반복 개폐
#
#  사용 모터:
#    J2(ID12/22) 어깨피치: -60°/+60° → 정면 수평
#    J3(ID13/23) 팔꿈치:   +50°/-50° → 약간 굽혀 고정
#    JG(ID17/27) 집게:     OPEN ↔ CLOSE 반복
#
#  범위 검증:
#    L J2 home=-176.75  -60°→-236.75  ✅ [min=-324.84 max=-172.44]
#    R J2 home=-181.67  +60°→-121.67  ✅ [min=-185.82 max=-31.79]
#    L J3 home=-183.16  +50°→-133.16  ✅
#    R J3 home=-180.12  -50°→-230.12  ✅
#    L JG home=-323.88  +50°→-273.88  ✅ (OPEN) [min=-368.61 max=-254.18]
#    L JG home=-323.88  -30°→-353.88  ✅ (CLOSE)
#    R JG home=-20.00   +50°→+30.00   ✅ (OPEN) [min=-70.00 max=55.00]
#    R JG home=-20.00   +20°→0.00     ✅ (CLOSE)
# ════════════════════════════════════════════════════════════════
def build_front_raise_gripper():
    HL = home_pose('L')
    HR = home_pose('R')

    # 팔 정면 들기 (J2 + J3 고정)
    FRONT_L = make_pose('L', J2=-60, J3=+50)
    FRONT_R = make_pose('R', J2=+60, J3=-50)

    # 집게 OPEN
    OPEN_L  = make_pose('L', J2=-60, J3=+50, JG=+50)
    OPEN_R  = make_pose('R', J2=+60, J3=-50, JG=+50)

    # 집게 CLOSE
    CLOSE_L = make_pose('L', J2=-60, J3=+50, JG=-30)
    CLOSE_R = make_pose('R', J2=+60, J3=-50, JG=+20)

    GO = 0.45   # 집게 이동 시간 (s)
    GH = 0.20   # 홀드 시간 (s)
    GM = 48     # play_ms

    return [
        (HL,      HR,      0.0, 80),   # 홈
        (FRONT_L, FRONT_R, 1.5, 65),  # 정면으로 들기
        # 집게 개폐 × 5회
        (OPEN_L,  OPEN_R,  GO,  GM),
        (OPEN_L,  OPEN_R,  GH,  GM),
        (CLOSE_L, CLOSE_R, GO,  GM),
        (CLOSE_L, CLOSE_R, GH,  GM),
        (OPEN_L,  OPEN_R,  GO,  GM),
        (OPEN_L,  OPEN_R,  GH,  GM),
        (CLOSE_L, CLOSE_R, GO,  GM),
        (CLOSE_L, CLOSE_R, GH,  GM),
        (OPEN_L,  OPEN_R,  GO,  GM),
        (OPEN_L,  OPEN_R,  GH,  GM),
        (CLOSE_L, CLOSE_R, GO,  GM),
        (CLOSE_L, CLOSE_R, GH,  GM),
        (OPEN_L,  OPEN_R,  GO,  GM),
        (OPEN_L,  OPEN_R,  GH,  GM),
        (CLOSE_L, CLOSE_R, GO,  GM),
        (FRONT_L, FRONT_R, 0.5, 65),  # 집게 홀드 해제
        (HL,      HR,      1.8, 80),  # 홈 복귀
    ]


# ════════════════════════════════════════════════════════════════
#  [3] 달리기 팔 동작
# ════════════════════════════════════════════════════════════════
#  J3 팔꿈치 90° 굽혀 고정, J2 어깨 피치만 앞뒤 교차 스윙
#  왼팔 앞→오른팔 앞 교대 (180° 위상차)
#  손목/집게 일절 변화 없음
#
#  사용 모터:
#    J3(ID13/23) 팔꿈치: +90°/-90° 굽혀 고정
#    J2(ID12/22) 어깨피치: 앞(−50°) ↔ 홈(0°) 교차
#
#  범위 검증:
#    L J2 home=-176.75  -50°→-226.75  ✅ (앞)  0°→-176.75  ✅ (뒤=홈)
#    R J2 home=-181.67  +50°→-131.67  ✅ (앞)  0°→-181.67  ✅ (뒤=홈)
#    L J3 home=-183.16  +90°→-93.16   ✅
#    R J3 home=-180.12  -90°→-270.12  ✅
#
#  ※ J2 홈이 이미 뒤쪽 한계 근처이므로 뒤 스윙은 홈(0)으로 충분
# ════════════════════════════════════════════════════════════════
def build_running():
    """ [3] 달리기: 팔꿈치 고정, 어깨만 리드미컬하게 스윙 """
    HL, HR = home_pose('L'), home_pose('R')
    BASE_L, BASE_R = make_pose('L', J3=+90), make_pose('R', J3=-90) # 준비 자세
    L_FWD_L, L_FWD_R = make_pose('L', J3=+90, J2=-50), make_pose('R', J3=-90, J2=0)   # 왼팔 앞
    R_FWD_L, R_FWD_R = make_pose('L', J3=+90, J2=0), make_pose('R', J3=-90, J2=+50)  # 오른팔 앞

    S_TIME = 0.8  # 스윙 속도
    P_MS = 60

    keys = [(HL, HR, 0.0, 100), (BASE_L, BASE_R, 1.5, 100)]
    for _ in range(4): # 4회 반복
        keys.append((L_FWD_L, L_FWD_R, S_TIME, P_MS))
        keys.append((R_FWD_L, R_FWD_R, S_TIME, P_MS))
    keys.append((HL, HR, 1.5, 100))
    return keys

def build_waving():
    """ [4] 인사하기: 오른팔을 높이 들고 양옆으로 흔들기 """
    HL, HR = home_pose('L'), home_pose('R')
    
    # J2(+100)로 팔을 높이 들고, J3(-30)로 팔꿈치를 살짝만 굽혀 자연스럽게 만듭니다.
    RAISE_R = make_pose('R', J2=+100, J3=-30)
    
    # J1(어깨 좌우) 값을 변경하여 손을 양옆으로 흔듭니다.
    WAVE_IN  = make_pose('R', J2=+100, J3=-30, J1=-35)
    WAVE_OUT = make_pose('R', J2=+100, J3=-30, J1=+35)

    T_RAISE = 1.5  # 팔을 드는 시간 (부드럽게)
    T_WAVE = 0.5   # 흔드는 속도 (적당히 빠르게)
    P_MS = 60

    keys = [(HL, HR, 0.0, 100), (HL, RAISE_R, T_RAISE, 120)]
    for _ in range(3): # 3번 왕복 흔들기
        keys.append((HL, WAVE_IN, T_WAVE, P_MS))
        keys.append((HL, WAVE_OUT, T_WAVE, P_MS))
    keys.append((HL, RAISE_R, T_WAVE, P_MS))
    keys.append((HL, HR, T_RAISE, 120)) # 다시 홈으로
    return keys

def build_punching():
    """ [5] 복싱 펀치: 양팔을 가드 올린 상태에서 번갈아 뻗기 """
    HL, HR = home_pose('L'), home_pose('R')
    
    # 가드 자세: 양팔을 살짝 앞으로 들고(J2), 팔꿈치를 굽힙니다(J3 90도).
    GUARD_L = make_pose('L', J2=-40, J3=+90)
    GUARD_R = make_pose('R', J2=+40, J3=-90)

    # 펀치 자세: 팔을 앞으로 뻗으며(J2 70도), 팔꿈치를 완전히 폅니다(J3 0도).
    PUNCH_L = make_pose('L', J2=-70, J3=0)
    PUNCH_R = make_pose('R', J2=+70, J3=0)

    T_PREP = 1.0     # 가드 올리는 시간
    T_PUNCH = 0.35   # 펀치 속도 (빠르고 절도있게!)
    T_RETRACT = 0.35 # 회수 속도
    P_MS = 40        # 모터 반응도 가장 타이트하게 설정

    keys = [(HL, HR, 0.0, 100), (GUARD_L, GUARD_R, T_PREP, 100)]
    for _ in range(3): # 원투 펀치 3세트 반복
        # 왼손 펀치 -> 가드 복귀
        keys.append((PUNCH_L, GUARD_R, T_PUNCH, P_MS))
        keys.append((GUARD_L, GUARD_R, T_RETRACT, P_MS))
        # 오른손 펀치 -> 가드 복귀
        keys.append((GUARD_L, PUNCH_R, T_PUNCH, P_MS))
        keys.append((GUARD_L, GUARD_R, T_RETRACT, P_MS))
    keys.append((HL, HR, T_PREP, 100))
    return keys

def build_handshake():
    """ [6] 악수 파동: 오른팔을 앞으로 뻗어 위아래로 부드럽게 흔들기 """
    HL, HR = home_pose('L'), home_pose('R')
    
    # 악수 준비 자세: 오른팔을 정면으로 뻗고(J2 +60), 팔꿈치는 살짝만 굽힙니다.
    READY_R = make_pose('R', J2=+60, J3=-20)
    
    # 파동 모션: 어깨(J2)를 위아래로 15도씩 움직입니다.
    UP_R   = make_pose('R', J2=+75, J3=-20)
    DOWN_R = make_pose('R', J2=+45, J3=-20)

    T_REACH = 1.5 # 손 뻗는 시간
    T_WAVE = 0.6  # 위아래 파동 속도 (점잖고 부드럽게)
    P_MS = 80

    keys = [(HL, HR, 0.0, 100), (HL, READY_R, T_REACH, 120)]
    for _ in range(4): # 4번 위아래 흔들기
        keys.append((HL, UP_R, T_WAVE, P_MS))
        keys.append((HL, DOWN_R, T_WAVE, P_MS))
    keys.append((HL, READY_R, T_WAVE, P_MS))
    keys.append((HL, HR, T_REACH, 120))
    return keys

# ════════════════════════════════════════════════════════════════
#  메인 제어
# ════════════════════════════════════════════════════════════════
MOTIONS = {
    '1': ('💪 이두컬 + 손목 회전', build_bicurl_wrist),
    '2': ('🤖 팔 정면 + 집게 개폐', build_front_raise_gripper),
    '3': ('🏃 달리기 팔 동작', build_running),
    '4': ('👋 한 팔 높이 들어 인사하기', build_waving),           # 추가
    '5': ('🥊 양팔 교차 원투 펀치', build_punching),              # 추가
    '6': ('🤝 앞으로 손 뻗어 악수 파동', build_handshake),         # 추가
}

def print_menu():
    print(f"\n{P}{'═'*62}{E}")
    print(f"{B}  🤖  듀얼암 모션 컨트롤러  ★ CSV 완전 미사용 ★{E}")
    print(f"{P}{'═'*62}{E}")
    for k, (label, _) in MOTIONS.items():
        print(f"  {Y}[{k}]{E}  {label}")
    print(f"  {Y}[h]{E}  🏠 홈 복귀")
    print(f"  {Y}[q]{E}  ❌ 종료")
    print(f"{P}{'─'*62}{E}")
    print(f"  왼팔  ID: J1=11 J2=12 J3=13 J4=14 J5=15 J6=16 JG=17")
    print(f"  오른팔 ID: J1=21 J2=22 J3=23 J4=24 J5=25 J6=26 JG=27")
    print(f"{P}{'─'*62}{E}")
    print("  키를 누르면 즉시 실행됩니다.")


def main():
    ap = argparse.ArgumentParser(description='듀얼암 모션 컨트롤러 (CSV 미사용)')
    ap.add_argument('--port',     default=DEVICE_PORT)
    ap.add_argument('--simulate', action='store_true', help='모터 없이 각도 출력')
    args = ap.parse_args()

    drv = None
    if not args.simulate:
        if not DXL_OK:
            print(f"{R}[ERROR] pip install dynamixel-sdk{E}"); sys.exit(1)
        try:
            drv = DualArmDxl(args.port)
        except IOError as e:
            print(f"{R}[ERROR] {e}{E}")
            print("  힌트: sudo chmod 666 /dev/ttyACM0  또는  --simulate")
            sys.exit(1)
    else:
        print(f"{Y}[시뮬] 모터 없이 각도 출력 모드{E}")

    player = MotionPlayer(drv, simulate=args.simulate)
    print_menu()

    try:
        while True:
            k = getch()
            if k == 'q':
                print(f"\n{C}종료합니다.{E}"); break
            elif k == 'h':
                player.stop()
                if drv: threading.Thread(target=drv.go_home, daemon=True).start()
                else:   print(f"\n{Y}[시뮬] 홈 복귀{E}"); print_menu()
            elif k in MOTIONS:
                label, builder = MOTIONS[k]
                player.stop()
                player.play(builder(), name=label)
    except KeyboardInterrupt:
        print(f"\n{C}[Ctrl+C]{E}")
    finally:
        player.stop()
        if drv:
            drv.go_home()
            drv.close()


if __name__ == '__main__':
    main()
