"""METT 후보 설계의 환자자료 생성과 운영 특성 계산."""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy.special import gammainccinv

from km import batched_km_median, batched_km_median_padded


LOG_2 = math.log(2.0)
SUPPORTED_DISTRIBUTIONS = ("exponential", "uniform", "weibull", "gamma", "lognormal")


def _check_sampling_inputs(
    shape: tuple[int, ...],
    median: float,
) -> None:
    """생존시간 생성 전에 공통 입력값을 확인한다."""
    if not shape or any(size <= 0 for size in shape):
        raise ValueError("shape의 모든 크기는 양의 정수여야 합니다.")
    if not math.isfinite(median) or median <= 0:
        raise ValueError("median은 유한한 양수여야 합니다.")


def _uniform_01(
    shape: tuple[int, ...],
    *,
    device: str | torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """0 이상 1 미만의 균등분포 난수를 만든다."""
    return torch.rand(
        shape,
        device=device,
        dtype=dtype,
        generator=generator,
    )


def _sample_exponential(
    shape: tuple[int, ...],
    rate: float,
    *,
    device: str | torch.device,
    dtype: torch.dtype,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """R의 ``rexp(..., rate=rate)``와 같은 지수분포 표본을 만든다."""
    if rate <= 0:
        raise ValueError("rate는 0보다 커야 합니다.")

    u = _uniform_01(
        shape,
        device=device,
        dtype=dtype,
        generator=generator,
    )
    u = u.clamp_min(torch.finfo(dtype).tiny)
    return -torch.log(u) / rate


def sample_event_times(
    shape: tuple[int, ...],
    median: float,
    distribution: str,
    *,
    weibull_shape: float = 2.0,
    gamma_shape: float = 2.0,
    lognormal_sigma: float = 0.5,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """지정한 분포에서 중앙값이 ``median``인 생존시간을 생성한다.

    Args:
        shape: 생성할 텐서 모양. 예: ``(nsim, n_max)``.
        median: 생성하려는 생존시간 분포의 중앙값.
        distribution: ``SUPPORTED_DISTRIBUTIONS`` 중 하나.
        weibull_shape: Weibull 분포의 shape. 기본값은 R 코드와 같은 2.0.
        gamma_shape: Gamma 분포의 shape. H0/H1에 동일하게 적용한다.
        lognormal_sigma: 로그 생존시간의 표준편차. H0/H1에 동일하게 적용한다.
        device, dtype, generator: PyTorch 계산 및 난수 설정.
    """
    _check_sampling_inputs(shape, median)
    distribution = distribution.lower()
    if distribution == "gamma" and (not math.isfinite(gamma_shape) or gamma_shape <= 0):
        raise ValueError("gamma_shape는 유한한 양수여야 합니다.")
    if distribution == "lognormal" and (not math.isfinite(lognormal_sigma) or lognormal_sigma <= 0):
        raise ValueError("lognormal_sigma는 유한한 양수여야 합니다.")

    if distribution == "exponential":
        return _sample_exponential(
            shape,
            rate=LOG_2 / median,
            device=device,
            dtype=dtype,
            generator=generator,
        )

    if distribution == "uniform":
        u = _uniform_01(
            shape,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        # 균등분포의 중앙값이 입력값이 되도록 상한을 2배로 둔다.
        return (2.0 * median) * u

    if distribution == "weibull":
        if weibull_shape <= 0:
            raise ValueError("weibull_shape은 0보다 커야 합니다.")

        u = _uniform_01(
            shape,
            device=device,
            dtype=dtype,
            generator=generator,
        )
        u = u.clamp_min(torch.finfo(dtype).tiny)
        # Weibull scale은 입력 중앙값에서 계산한다.
        scale = median / (LOG_2 ** (1.0 / weibull_shape))
        return scale * (-torch.log(u)) ** (1.0 / weibull_shape)

    if distribution == "gamma":
        # Gamma의 중앙값은 shape × scale과 다르므로 분위수로 scale을 구한다.
        unit_median = float(gammainccinv(gamma_shape, 0.5))
        if not math.isfinite(unit_median) or unit_median <= 0:
            raise ValueError("gamma_shape가 너무 극단적이어서 중앙값을 계산할 수 없습니다.")
        scale = median / unit_median
        if not math.isfinite(scale):
            raise ValueError("gamma_shape와 median 조합에서 유한한 scale을 계산할 수 없습니다.")
        u = _uniform_01(shape, device="cpu", dtype=dtype, generator=generator)
        unit_samples = gammainccinv(gamma_shape, u.numpy().clip(min=np.finfo(np.float64).tiny))
        samples = torch.from_numpy(np.asarray(unit_samples * scale, dtype=np.float64)).to(
            device=device, dtype=dtype)
        if not torch.isfinite(samples).all():
            raise ValueError("gamma_shape가 너무 극단적이어서 유한한 생존시간을 생성할 수 없습니다.")
        return samples

    if distribution == "lognormal":
        # log(T)의 평균을 log(median)으로 두면 입력값이 중앙값이 된다.
        u = _uniform_01(shape, device="cpu", dtype=dtype, generator=generator)
        u = u.clamp_min(torch.finfo(dtype).tiny)
        samples = (median * torch.exp(lognormal_sigma * torch.special.ndtri(u))).to(device)
        if not torch.isfinite(samples).all() or (samples <= 0).any():
            raise ValueError("lognormal_sigma가 너무 커서 양의 유한한 생존시간을 생성할 수 없습니다.")
        return samples

    supported = ", ".join(SUPPORTED_DISTRIBUTIONS)
    raise ValueError(
        f"지원하지 않는 distribution입니다: {distribution!r}. "
        f"사용 가능한 값: {supported}"
    )


def _joint_rejection_counts(
    median_stage1,
    median_stage2,
    lambda1,
    lambda2,
):
    """모든 두 임계값 조합의 최종 기각 횟수를 정수로 계산한다."""
    # 구간별 빈도를 누적해 모든 임계값 조합의 횟수를 한 번에 구한다.
    lambda1_sorted, order1 = lambda1.sort()
    lambda2_sorted, order2 = lambda2.sort()
    bin1 = torch.searchsorted(lambda1_sorted, median_stage1, right=False)
    bin2 = torch.searchsorted(lambda2_sorted, median_stage2, right=False)

    n_count = median_stage2.shape[0]
    l1_bins = lambda1.numel() + 1
    l2_bins = lambda2.numel() + 1
    cells_per_n = l1_bins * l2_bins
    cell = bin1.unsqueeze(0) * l2_bins + bin2
    offset = torch.arange(n_count, device=median_stage2.device).unsqueeze(1) * cells_per_n
    histogram = torch.bincount(
        (cell + offset).reshape(-1),
        minlength=n_count * cells_per_n,
    ).reshape(n_count, l1_bins, l2_bins)

    suffix = histogram.flip((1, 2)).cumsum(1).cumsum(2).flip((1, 2))
    # 정수 횟수는 오류율 경계 판정에 사용한다.
    counts_sorted = suffix[:, 1:, 1:]

    inverse1 = torch.empty_like(order1)
    inverse2 = torch.empty_like(order2)
    inverse1[order1] = torch.arange(order1.numel(), device=order1.device)
    inverse2[order2] = torch.arange(order2.numel(), device=order2.device)
    return counts_sorted.index_select(1, inverse1).index_select(2, inverse2)


def batched_opres(
    mu_true: float,
    lambda1_grid,
    lambda2_grid,
    n1: int,
    n_grid,
    accrual_rate: float,
    FUP: float,
    nsim: int,
    *,
    distribution: str = "exponential",
    weibull_shape: float = 2.0,
    gamma_shape: float = 2.0,
    lognormal_sigma: float = 0.5,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
    generator: torch.Generator | None = None,
) -> dict:
    """한 ``n1``에서 모든 ``(n, lambda1, lambda2)`` 후보를 평가한다.

    KM 중앙값이 관측되지 않으면 ``max(t_event)``를 사용한다.

    환자 도착 간격과 생존시간은 항상 CPU에서 생성한 뒤 ``device``로
    복사하여 계산한다. ``generator``를 전달할 때는 CPU Generator를 사용한다.
    생략하면 CPU의 기본 난수 상태를 사용하므로 호출마다 자료가 달라진다.

    Returns:
        각 값의 모양은 ``(n 후보 수, lambda1 후보 수, lambda2 후보 수)``다.
        ``rejection_count``는 같은 모양의 int64 원시 기각 횟수다.
    """
    # n_grid는 2단계 추가 수가 아니라 최종 총 환자 수다.
    n_values = list(n_grid)
    lambda1_values = list(lambda1_grid)
    lambda2_values = list(lambda2_grid)

    if not n_values:
        raise ValueError("n_grid에는 하나 이상의 총 표본 수 후보가 필요합니다.")
    if not lambda1_values:
        raise ValueError("lambda1_grid에는 하나 이상의 후보가 필요합니다.")
    if not lambda2_values:
        raise ValueError("lambda2_grid에는 하나 이상의 후보가 필요합니다.")
    if n1 <= 0:
        raise ValueError("n1은 0보다 커야 합니다.")
    if nsim <= 0:
        raise ValueError("nsim은 0보다 커야 합니다.")
    if accrual_rate <= 0:
        raise ValueError("accrual_rate는 0보다 커야 합니다.")
    if FUP < 0:
        raise ValueError("FUP는 0 이상이어야 합니다.")
    # GPU Generator는 CPU 난수 순서를 재현하지 못하므로 받지 않는다.
    if generator is not None and torch.device(generator.device).type != "cpu":
        raise ValueError(
            "환자자료는 CPU에서 생성합니다. "
            "generator에는 torch.Generator(device='cpu').manual_seed(seed)를 전달하세요."
        )

    n_grid_t = torch.tensor(n_values, dtype=torch.long, device=device)
    lambda1_t = torch.tensor(lambda1_values, dtype=dtype, device=device)
    lambda2_t = torch.tensor(lambda2_values, dtype=dtype, device=device)

    n_count = int(n_grid_t.numel())
    lambda1_count = int(lambda1_t.numel())
    lambda2_count = int(lambda2_t.numel())
    n_max = int(n_grid_t.max().item())

    if int(n_grid_t.min().item()) <= n1:
        raise ValueError("모든 총 표본 수 n은 n1보다 커야 합니다.")

    # 도착 간격과 생존시간은 CPU에서 생성한 뒤 계산 장치로 보낸다.
    wait_t = _sample_exponential(
        (nsim, n_max),
        rate=accrual_rate,
        device="cpu",
        dtype=dtype,
        generator=generator,
    ).to(device)
    event_t = sample_event_times(
        (nsim, n_max),
        median=mu_true,
        distribution=distribution,
        weibull_shape=weibull_shape,
        gamma_shape=gamma_shape,
        lognormal_sigma=lognormal_sigma,
        device="cpu",
        dtype=dtype,
        generator=generator,
    ).to(device)
    arrival = torch.cumsum(wait_t, dim=-1)

    # n1+1번째 환자 도착 시 첫 n1명의 자료로 중간 분석한다.
    tobs1 = arrival[:, n1]
    arrival_stage1 = arrival[:, :n1]
    event_stage1 = event_t[:, :n1]
    is_event_stage1 = (
        arrival_stage1 + event_stage1
    ) <= tobs1.unsqueeze(-1)
    observed_time_stage1 = torch.where(
        is_event_stage1,
        event_stage1,
        tobs1.unsqueeze(-1) - arrival_stage1,
    )
    event_indicator_stage1 = is_event_stage1.to(dtype)
    median_stage1 = batched_km_median(
        observed_time_stage1,
        event_indicator_stage1,
    )

    early_stop = (
        median_stage1.unsqueeze(-1) <= lambda1_t.unsqueeze(0)
    )  # (nsim, lambda1_count)

    # n번째 환자 도착 후 FUP가 지난 시점에 최종 분석한다.
    tobs2 = arrival.index_select(-1, n_grid_t - 1).T + FUP

    position = torch.arange(n_max, device=device).view(1, 1, n_max)
    valid_patient = position < n_grid_t.view(n_count, 1, 1)

    arrival_b = arrival.unsqueeze(0)
    event_b = event_t.unsqueeze(0)
    tobs2_b = tobs2.unsqueeze(-1)

    is_event_stage2 = (
        ((arrival_b + event_b) <= tobs2_b) & valid_patient
    )
    observed_time_stage2 = torch.where(
        is_event_stage2,
        event_b.expand(n_count, -1, -1),
        tobs2_b - arrival_b,
    )
    infinity = torch.tensor(float("inf"), device=device, dtype=dtype)
    observed_time_stage2 = torch.where(
        valid_patient,
        observed_time_stage2,
        infinity,
    )
    event_indicator_stage2 = is_event_stage2.to(dtype)

    batch_count = n_count * nsim
    valid_count_flat = (
        n_grid_t.view(n_count, 1)
        .expand(n_count, nsim)
        .reshape(batch_count)
    )
    median_stage2 = batched_km_median_padded(
        observed_time_stage2.reshape(batch_count, n_max),
        event_indicator_stage2.reshape(batch_count, n_max),
        valid_count_flat,
    ).reshape(n_count, nsim)

    rejection_count = _joint_rejection_counts(
        median_stage1, median_stage2, lambda1_t, lambda2_t,
    )
    phat = rejection_count.to(dtype) / nsim

    earlystop_by_lambda1 = early_stop.to(dtype).mean(dim=0)
    earlystop = (
        earlystop_by_lambda1.view(1, lambda1_count, 1)
        .expand(n_count, lambda1_count, lambda2_count)
        .contiguous()
    )

    # 조기종료 시 n1명, 계속 진행 시 총 n명을 사용한다.
    early_stop_b = early_stop.unsqueeze(0)  # (1, nsim, lambda1_count)
    n1_t = torch.tensor(float(n1), device=device, dtype=dtype)
    n_total_t = n_grid_t.to(dtype).view(n_count, 1, 1)
    patient_count = torch.where(early_stop_b, n1_t, n_total_t)
    mpts_by_n_lambda1 = patient_count.mean(dim=1)
    mpts = (
        mpts_by_n_lambda1.unsqueeze(-1)
        .expand(n_count, lambda1_count, lambda2_count)
        .contiguous()
    )

    # 조기종료 시 tobs1, 계속 진행 시 tobs2가 종료 시점이다.
    early_stop_for_trials = early_stop.unsqueeze(0)
    trial_time = torch.where(
        early_stop_for_trials,
        tobs1.view(1, nsim, 1),
        tobs2.unsqueeze(-1),
    )
    mtrial_by_n_lambda1 = trial_time.mean(dim=1)
    mtrial = (
        mtrial_by_n_lambda1.unsqueeze(-1)
        .expand(n_count, lambda1_count, lambda2_count)
        .contiguous()
    )

    return {
        "phat": phat.cpu().numpy(),
        "rejection_count": rejection_count.cpu().numpy(),
        "earlystop": earlystop.cpu().numpy(),
        "mpts": mpts.cpu().numpy(),
        "mtrial": mtrial.cpu().numpy(),
    }
