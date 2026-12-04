"""배치 Kaplan–Meier 중앙값 계산.

동일 시점에는 사건을 검열보다 먼저 처리한다. 생존확률이 0.5에서
평평해지면 다음 하강 시점과의 중점을 사용한다. 중앙값을 관찰하지
못하면 METT의 ``max(t_event)`` 규칙을 적용한다.
"""
import torch


def _sort_event_first(t_event: torch.Tensor, t_ind: torch.Tensor):
    """Tie 시 event(ind=1) 먼저 오도록 정렬 (R survfit 호환).

    2-pass stable sort: ind 내림차순 → t 오름차순 (stable).
    Returns: (sorted_t, sorted_ind)
    """
    # 1: ind 내림차순으로 (event=1이 censor=0보다 앞)
    _, idx1 = torch.sort(-t_ind.to(t_event.dtype), dim=-1, stable=True)
    t_mid = t_event.gather(-1, idx1)
    ind_mid = t_ind.gather(-1, idx1)
    # 2: t 오름차순 (stable — 동률 시 event-first 유지)
    sorted_t, idx2 = torch.sort(t_mid, dim=-1, stable=True)
    sorted_ind = ind_mid.gather(-1, idx2)
    return sorted_t, sorted_ind


def batched_km_median(
    t_event: torch.Tensor,
    t_ind: torch.Tensor,
    eps: float = 1e-9,
) -> torch.Tensor:
    """
    Args:
        t_event: (B, n) or (n,) float — 관측 시간
        t_ind:   (B, n) or (n,) {0, 1} — 1=event, 0=censored
        eps:     plateau 판정 tolerance (S == 0.5 vs S < 0.5 구분)
    Returns:
        median:  (B,) or scalar — R quantile.survfit 호환 median
    """
    squeeze = t_event.dim() == 1
    if squeeze:
        t_event = t_event.unsqueeze(0)
        t_ind = t_ind.unsqueeze(0)

    B, n = t_event.shape
    sorted_t, sorted_ind = _sort_event_first(t_event, t_ind.to(t_event.dtype))
    at_risk = torch.arange(
        n, 0, -1, device=t_event.device, dtype=t_event.dtype
    ).expand(B, -1)
    step = 1.0 - sorted_ind / at_risk
    S = torch.cumprod(step, dim=-1)

    # has_median: min(S) <= 0.5 (R: min(fit$surv) > 0.5 가 NA 조건)
    has_median = S.min(dim=-1).values <= 0.5 + eps

    # t_low: 처음으로 S <= 0.5 (plateau 포함)
    below = S <= 0.5 + eps
    first_idx = below.to(t_event.dtype).argmax(dim=-1)
    t_low = sorted_t.gather(-1, first_idx.unsqueeze(-1)).squeeze(-1)
    S_low = S.gather(-1, first_idx.unsqueeze(-1)).squeeze(-1)

    # plateau 판정: S_low ≈ 0.5 (strict 미만이 아님)
    on_plateau = (S_low > 0.5 - eps) & (S_low < 0.5 + eps)

    # t_high: 처음으로 S < 0.5 (strict). plateau 다음 강하 시점.
    below_strict = S < 0.5 - eps
    has_strict = below_strict.any(dim=-1)
    next_idx = below_strict.to(t_event.dtype).argmax(dim=-1)
    t_high = sorted_t.gather(-1, next_idx.unsqueeze(-1)).squeeze(-1)

    # plateau & strict drop 존재 → midpoint. 아니면 t_low.
    median = torch.where(
        on_plateau & has_strict,
        0.5 * (t_low + t_high),
        t_low,
    )
    # has_median 아니면 max(t_event)
    median = torch.where(has_median, median, sorted_t[:, -1])

    return median.squeeze(0) if squeeze else median


def batched_km_median_padded(
    t_event: torch.Tensor,
    t_ind: torch.Tensor,
    n_valid: torch.Tensor,
    eps: float = 1e-9,
) -> torch.Tensor:
    """KM median for batches with variable lengths (padding 처리).

    Padding 규약:
        - 유효 위치 [0, n_valid[b])에는 실제 (t_event, t_ind) 값
        - 패딩 위치 [n_valid[b], M)에는 t_event = +inf, t_ind = 0
          → 정렬 시 끝으로 가고 step=1로 S 변화 없음
        - at_risk는 유효 위치에서 (n_valid - i), 패딩 위치는 clamp(min=1)

    Args:
        t_event: (B, M) — padded
        t_ind:   (B, M) — padded with 0
        n_valid: (B,)   — 유효 위치 개수
    Returns:
        median: (B,)
    """
    B, M = t_event.shape
    dtype = t_event.dtype

    # tie 시 event 먼저 (R survfit 호환). 패딩 위치는 t=+inf, ind=0이므로
    # event-first 정렬도 자동으로 패딩은 끝으로 보냄.
    sorted_t, sorted_ind = _sort_event_first(t_event, t_ind.to(dtype))

    i_arr = torch.arange(M, device=t_event.device, dtype=dtype).unsqueeze(0).expand(B, M)
    at_risk = (n_valid.unsqueeze(-1).to(dtype) - i_arr).clamp(min=1.0)
    step = 1.0 - sorted_ind / at_risk
    S = torch.cumprod(step, dim=-1)

    has_median = S.min(dim=-1).values <= 0.5 + eps

    below = S <= 0.5 + eps
    first_idx = below.to(dtype).argmax(dim=-1)
    t_low = sorted_t.gather(-1, first_idx.unsqueeze(-1)).squeeze(-1)
    S_low = S.gather(-1, first_idx.unsqueeze(-1)).squeeze(-1)
    on_plateau = (S_low > 0.5 - eps) & (S_low < 0.5 + eps)

    below_strict = S < 0.5 - eps
    has_strict = below_strict.any(dim=-1)
    next_idx = below_strict.to(dtype).argmax(dim=-1)
    t_high = sorted_t.gather(-1, next_idx.unsqueeze(-1)).squeeze(-1)

    median = torch.where(
        on_plateau & has_strict,
        0.5 * (t_low + t_high),
        t_low,
    )

    # has_median 아니면 마지막 유효 t (R: max(t.event))
    last_valid_idx = (n_valid - 1).clamp(min=0).long()
    max_valid_t = sorted_t.gather(-1, last_valid_idx.unsqueeze(-1)).squeeze(-1)
    median = torch.where(has_median, median, max_valid_t)

    return median
