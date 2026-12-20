"""
tactile_types.py
=================
여러 모듈(시각화, 보정, IO, 실제 센서 통신)에서 공통으로 쓰는 데이터 구조.
순환 import를 피하기 위해 별도 파일로 분리했습니다.
"""

from dataclasses import dataclass
from abc import ABC, abstractmethod

import numpy as np

DEFAULT_TAXEL_ROWS = 16
DEFAULT_TAXEL_COLS = 16


@dataclass
class TactileFrame:
    """센서 한 프레임 분량의 데이터.

    taxel_normal / taxel_shear로 나눈 이유: PaXini 공식 스펙에 "3차원 배열 분포력"
    (탁셀 하나당 법선력 + 전단력 2축까지 측정) 옵션이 명시되어 있어서,
    단순 압력 스칼라 히트맵이 아니라 탁셀별 힘 벡터를 표현할 수 있게 구조를 맞췄습니다.
    """
    timestamp: float          # 초 단위, 시작 시점 기준 경과 시간
    wrench: np.ndarray        # shape (6,) -> Fx, Fy, Fz, Tx, Ty, Tz (전체 패드 합력)
    taxel_normal: np.ndarray  # shape (rows, cols)     - 탁셀별 법선력 분포
    taxel_shear: np.ndarray   # shape (rows, cols, 2)  - 탁셀별 전단력 벡터 (fx, fy)


class TactileDataSource(ABC):
    """더미 생성기든 실제 센서든 이 인터페이스만 따르면
    시각화/녹화 코드는 그대로 재사용 가능."""

    @abstractmethod
    def read(self) -> TactileFrame:
        raise NotImplementedError
