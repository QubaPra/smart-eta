"""Optional zero-dependency drop-in adapter for ``tqdm``.

``tqdm`` is imported lazily inside ``smart_tqdm()`` so ``smart-eta`` keeps zero
required runtime dependencies.

Example:
    >>> from smart_eta.tqdm import smart_tqdm
    >>> for item in smart_tqdm(items, smoothness=0.35):
    ...     process(item)
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

from smart_eta.estimator import SmartETA


def smart_tqdm(
    iterable: Optional[Iterable[Any]] = None,
    *,
    smoothness: float = 0.35,
    min_update_interval: float = 0.05,
    **tqdm_kwargs: Any,
) -> Any:
    """Create a ``tqdm`` progress bar whose ETA and speed are powered by :class:`SmartETA`.

    Accepts all standard ``tqdm`` keyword arguments (``total``, ``initial``, ``unit``,
    ``unit_scale``, ``desc``, etc.).
    """
    try:
        from tqdm.auto import tqdm as _TqdmBase
    except ImportError as exc:
        raise ImportError(
            "smart_eta.tqdm requires 'tqdm' to be installed (pip install tqdm)."
        ) from exc

    class _SmartTqdm(_TqdmBase):  # type: ignore[misc,valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self._eta_unit = kwargs.get("unit", "it")
            if "bar_format" not in kwargs:
                kwargs["bar_format"] = (
                    "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{postfix}]"
                )
            super().__init__(*args, **kwargs)
            self.smart_eta = SmartETA(
                total=self.total,
                initial=float(self.initial or 0.0),
                smoothness=smoothness,
                min_update_interval=min_update_interval,
            )
            self.set_postfix_str("--:--", refresh=False)

        def update(self, n: float = 1) -> Optional[bool]:
            if self.total != self.smart_eta.total:
                self.smart_eta.set_total(self.total)
            self.smart_eta.advance(float(n))
            self.set_postfix_str(
                f"{self.smart_eta.format_eta()}, "
                f"{self.smart_eta.format_speed(unit=self._eta_unit)}",
                refresh=False,
            )
            return super().update(n)

    return _SmartTqdm(iterable, **tqdm_kwargs)
