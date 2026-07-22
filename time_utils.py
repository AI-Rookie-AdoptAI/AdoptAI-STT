"""서비스의 사용자 기준 날짜 유틸리티."""

from datetime import date, datetime, timedelta, timezone

# 대한민국은 일광절약시간을 사용하지 않으므로 고정 UTC+9가 정확하며,
# 컨테이너에 tzdata가 없어도 동작한다.
KOREA_TIMEZONE = timezone(timedelta(hours=9), name="Asia/Seoul")


def korea_today() -> date:
    """현재 시각을 대한민국 기준 날짜로 반환한다."""
    return datetime.now(KOREA_TIMEZONE).date()
