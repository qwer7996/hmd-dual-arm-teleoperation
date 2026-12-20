"""
tactile_calibration.py
=======================
PaXini PX-6AX GEN3 센서 캘리브레이션 로딩/적용 모듈.

PXSR이 내부적으로 어떤 보정 알고리즘(온도 보상, 축간 커플링 제거 등)을 쓰는지는
공개되어 있지 않습니다. 이 모듈은 가장 기본적인 선형 보정 모델만 구현합니다:

    calibrated = (raw - offset) * gain

번들 동봉 캘리브레이션 XLSX 파일(예: PXSR-STDCP03B.xlsx)의 실제 시트/컬럼
구조를 아직 확인하지 못했습니다. load_calibration_xlsx()는 "이런 형식일
가능성이 높다"는 가정으로 짠 뼈대이며, 실제 파일을 받으면 시트 이름과
컬럼 위치를 맞게 고쳐야 합니다. (경고 메시지로 어디를 고쳐야 하는지 표시됩니다.)

XLSX 없이도 쓸 수 있는 방법: capture_zero_offset()으로 무부하 상태에서
소프트웨어적으로 영점을 잡고 save_calibration_json()으로 저장해두면,
다음 실행부터는 load_calibration_json()으로 바로 불러올 수 있습니다.
"""

import json
from dataclasses import dataclass

import numpy as np

try:
    import openpyxl
except ImportError:
    openpyxl = None


@dataclass
class CalibrationData:
    wrench_offset: np.ndarray   # shape (6,)          - Fx..Tz 영점
    wrench_gain: np.ndarray     # shape (6,)          - 축별 스케일 계수 (기본 1.0)
    taxel_offset: np.ndarray    # shape (rows, cols)  - 탁셀별 영점
    taxel_gain: np.ndarray      # shape (rows, cols)  - 탁셀별 게인 (기본 1.0)
    source: str = "identity (미보정)"

    @classmethod
    def identity(cls, taxel_rows: int, taxel_cols: int) -> "CalibrationData":
        """보정 파일이 없을 때 쓰는 기본값 - 원시값을 그대로 통과시킴."""
        return cls(
            wrench_offset=np.zeros(6),
            wrench_gain=np.ones(6),
            taxel_offset=np.zeros((taxel_rows, taxel_cols)),
            taxel_gain=np.ones((taxel_rows, taxel_cols)),
            source="identity (미보정)",
        )


def apply_calibration(calib: CalibrationData, raw_wrench: np.ndarray, raw_taxels: np.ndarray):
    """원시값에 영점/게인 보정을 적용."""
    wrench = (raw_wrench - calib.wrench_offset) * calib.wrench_gain
    taxels = (raw_taxels - calib.taxel_offset) * calib.taxel_gain
    return wrench, taxels


def capture_zero_offset(source, sample_rate_hz: float = 100.0, duration_sec: float = 2.0):
    """
    센서에 아무 접촉도 없는 상태로 duration_sec 동안 여러 프레임을 읽어 평균내서
    영점을 구함. PXSR의 "무부하 기준선 설정"을 소프트웨어적으로 대체하는 함수.

    !! 반드시 센서에 아무것도 닿지 않은 상태(허공에 띄운 상태)에서 호출할 것 !!

    반환: (wrench_offset shape(6,), taxel_offset shape(rows,cols))
    """
    n_samples = max(1, int(duration_sec * sample_rate_hz))
    wrench_samples = []
    taxel_samples = []
    for _ in range(n_samples):
        frame = source.read()
        wrench_samples.append(frame.wrench)
        taxel_samples.append(frame.taxel_normal)  # 전단력 벡터장은 무부하 시 평균 0에 가까워 별도 보정 생략

    wrench_offset = np.mean(wrench_samples, axis=0)
    taxel_offset = np.mean(taxel_samples, axis=0)
    return wrench_offset, taxel_offset


def save_calibration_json(calib: CalibrationData, path: str):
    """캡처한 영점 등을 JSON으로 저장해 다음 실행 때 재사용."""
    payload = {
        "wrench_offset": calib.wrench_offset.tolist(),
        "wrench_gain": calib.wrench_gain.tolist(),
        "taxel_offset": calib.taxel_offset.tolist(),
        "taxel_gain": calib.taxel_gain.tolist(),
        "source": calib.source,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def load_calibration_json(path: str) -> CalibrationData:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return CalibrationData(
        wrench_offset=np.array(payload["wrench_offset"], dtype=np.float64),
        wrench_gain=np.array(payload["wrench_gain"], dtype=np.float64),
        taxel_offset=np.array(payload["taxel_offset"], dtype=np.float64),
        taxel_gain=np.array(payload["taxel_gain"], dtype=np.float64),
        source=payload.get("source", path),
    )


def load_calibration_xlsx(path: str, taxel_rows: int, taxel_cols: int) -> CalibrationData:
    """
    !! 실제 PXSR 캘리브레이션 XLSX 파일 구조를 아직 확인하지 못했습니다 !!
    아래는 가정한 형식이며, 실제 파일을 받으면 시트 이름/컬럼 위치를 맞게 고쳐야 합니다.

    가정한 형식:
      - "zero_offset" 시트: A열=축 이름(Fx,Fy,Fz,Tx,Ty,Tz), B열=오프셋 값 (2행부터 데이터)
      - "taxel_map" 시트: row, col, offset, gain 컬럼 (2행부터 데이터)
    """
    if openpyxl is None:
        raise RuntimeError("openpyxl이 설치되어 있지 않습니다: pip install openpyxl --break-system-packages")

    wb = openpyxl.load_workbook(path, data_only=True)
    calib = CalibrationData.identity(taxel_rows, taxel_cols)

    axis_index = {"Fx": 0, "Fy": 1, "Fz": 2, "Tx": 3, "Ty": 4, "Tz": 5}
    if "zero_offset" in wb.sheetnames:
        ws = wb["zero_offset"]
        for row in ws.iter_rows(min_row=2, values_only=True):
            if not row or row[0] is None:
                continue
            axis_name, value = row[0], row[1]
            if axis_name in axis_index and value is not None:
                calib.wrench_offset[axis_index[axis_name]] = float(value)
    else:
        print(f"[경고] '{path}'에 'zero_offset' 시트가 없습니다. "
              f"실제 파일의 시트 이름을 확인해서 load_calibration_xlsx()를 수정하세요.")

    if "taxel_map" in wb.sheetnames:
        ws = wb["taxel_map"]
        for row in ws.iter_rows(min_row=2, values_only=True):
            if not row or row[0] is None:
                continue
            padded = list(row) + [None] * 4
            r, c, offset, gain = padded[0], padded[1], padded[2], padded[3]
            if r is None or c is None:
                continue
            r, c = int(r), int(c)
            if 0 <= r < taxel_rows and 0 <= c < taxel_cols:
                if offset is not None:
                    calib.taxel_offset[r, c] = float(offset)
                if gain is not None:
                    calib.taxel_gain[r, c] = float(gain)
    else:
        print(f"[경고] '{path}'에 'taxel_map' 시트가 없습니다. "
              f"실제 파일의 시트 이름을 확인해서 load_calibration_xlsx()를 수정하세요.")

    calib.source = path
    return calib
