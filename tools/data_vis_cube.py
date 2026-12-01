"""高光谱立方体可视化：正视 RGB 面和两个真实光谱切面。"""

import argparse
from pathlib import Path

import numpy as np


DEFAULT_RGB_BANDS = (29, 19, 9)


def load_mat(mat_path, key="cube"):
    """读取指定的 MAT 变量，或使用文件中的第一个三维数组。"""
    from scipy.io import loadmat

    try:
        variables = loadmat(mat_path)
    except NotImplementedError:
        import mat73

        variables = mat73.loadmat(str(mat_path))

    if key in variables:
        return variables[key]
    for name, value in variables.items():
        if not name.startswith("__") and isinstance(value, np.ndarray) and value.ndim == 3:
            return value
    raise ValueError(f"MAT 文件中没有变量 {key!r} 或可用的三维数组")


def _as_hwc(data, layout, axes=""):
    data = np.asarray(data)
    if data.ndim != 3:
        raise ValueError(f"需要三维高光谱数据，实际形状为 {data.shape}")
    if layout == "auto":
        if axes.endswith(("YX",)) and axes[0] in "CS":
            layout = "chw"
        elif axes.startswith("YX") and axes[-1] in "CS":
            layout = "hwc"
        elif data.shape[0] == data.shape[1] != data.shape[2]:
            # C2Seg 的 HWC TIFF 可被 tifffile 标记为 QYX。
            layout = "hwc"
        elif data.shape[1] == data.shape[2] != data.shape[0]:
            layout = "chw"
        elif data.shape[0] < min(data.shape[1:]):
            layout = "chw"
        else:
            layout = "hwc"
    return np.moveaxis(data, 0, -1) if layout == "chw" else data


def load_tiff(tiff_path, downsample=4, layout="auto"):
    """读取 TIFF 并返回 HWC 数组，仅对空间轴降采样。"""
    import tifffile

    if downsample < 1:
        raise ValueError("空间降采样因子必须大于或等于 1")
    with tifffile.TiffFile(tiff_path) as tif:
        series = tif.series[0]
        data = _as_hwc(series.asarray(), layout, series.axes)
    return data[::downsample, ::downsample, :]


def load_cube(img_path, *, mat_key="cube", layout="auto"):
    """读取 .mat、.tif 或 .tiff 文件。"""
    path = Path(img_path)
    suffix = path.suffix.lower()
    if suffix in {".tif", ".tiff"}:
        return load_tiff(path, downsample=1, layout=layout)
    if suffix == ".mat":
        return _as_hwc(load_mat(path, mat_key), layout)
    raise ValueError(f"不支持的文件格式：{suffix}")


def _display_limits(values):
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("用于可视化的波段或切面没有有效数值")
    low, high = np.percentile(finite, (2, 98))
    return float(low), float(high if high > low else low + 1)


def _normalized(values, limits):
    low, high = limits
    return np.nan_to_num(np.clip((values.astype(np.float64) - low) / (high - low), 0, 1))


def render_cube(data, save_path, *, bands=DEFAULT_RGB_BANDS, dpi=240, max_spatial_size=256):
    """渲染 HWC 数据。RGB 波段从 1 开始，光谱切面共享同一强度色标。"""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure
    from matplotlib import colormaps
    from matplotlib.transforms import Affine2D

    height, width, count = data.shape
    bands = tuple(bands)
    if len(bands) != 3 or any(b < 1 or b > count for b in bands):
        raise ValueError(f"请提供三个介于 1 和 {count} 之间的 RGB 波段编号")
    if min(height, width) < 1 or max_spatial_size < 1 or dpi < 1:
        raise ValueError("空间尺寸、绘制上限和 DPI 必须为正数")

    y_idx = np.linspace(0, height - 1, min(height, max_spatial_size), dtype=int)
    x_idx = np.linspace(0, width - 1, min(width, max_spatial_size), dtype=int)
    rgb_channels = [data[np.ix_(y_idx, x_idx, [band - 1])][..., 0] for band in bands]
    rgb_front = np.stack([_normalized(a, _display_limits(a)) for a in rgb_channels], axis=-1)
    top_spectra = data[0, x_idx, :].T
    right_spectra = data[y_idx, -1, :]
    side_values = np.concatenate((top_spectra.ravel(), right_spectra.ravel()))
    side_norm = Normalize(*_display_limits(side_values), clip=True)
    side_cmap = colormaps["turbo"]

    fig = Figure(figsize=(3.2, 3.2), facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([.05, .05, .90, .90])
    ax.set_axis_off()
    face_width = width / max(height, width)
    face_height = height / max(height, width)
    depth_x, depth_y = .25, .22
    # 正面保持原始宽高比。两个切面均从近端的第一个波段向远端展开。
    top_projection = Affine2D.from_values(face_width, 0, depth_x, depth_y, 0, face_height)
    right_projection = Affine2D.from_values(depth_x, depth_y, 0, face_height, face_width, 0)
    options = dict(extent=(0, 1, 0, 1), interpolation="nearest")
    ax.imshow(side_cmap(side_norm(top_spectra)), origin="lower",
              transform=top_projection + ax.transData, **options)
    ax.imshow(side_cmap(side_norm(right_spectra)), origin="upper",
              transform=right_projection + ax.transData, **options)
    ax.imshow(rgb_front, origin="upper", interpolation="nearest",
              extent=(0, face_width, 0, face_height))
    ax.set(xlim=(0, face_width + depth_x), ylim=(0, face_height + depth_y), aspect="equal")

    output = Path(save_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi)
    return output


def auto_cube_screenshot(img_path, bands=None, save_path="hsi_cube.png", delay=5000):
    """兼容原截图入口。静态渲染无需等待，保留 delay 参数以兼容已有调用。"""
    return render_cube(
        load_cube(img_path), save_path, bands=DEFAULT_RGB_BANDS if bands is None else bands
    )


def view_cube_only(img_path, bands=None, downsample=4):
    """用 Spectral Python 打开交互式立方体预览。"""
    import wx
    from spectral import settings, view_cube

    settings.WX_GL_DEPTH_SIZE = 16
    app = wx.App()
    data = load_cube(img_path)[::downsample, ::downsample, :]
    view_cube(data, bands=DEFAULT_RGB_BANDS if bands is None else bands, background=(1, 1, 1))
    app.MainLoop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="高光谱 MAT 或 TIFF 文件")
    parser.add_argument("-o", "--output", type=Path, help="输出路径（默认 <输入名>_cube.png）")
    parser.add_argument("--bands", nargs=3, type=int, default=DEFAULT_RGB_BANDS,
                        metavar=("R", "G", "B"), help="从 1 开始的波段编号（默认 29 19 9）")
    parser.add_argument("--layout", choices=("auto", "hwc", "chw"), default="auto")
    parser.add_argument("--mat-key", default="cube", help="MAT 文件的变量名")
    parser.add_argument("--dpi", type=int, default=240)
    args = parser.parse_args()

    data = load_cube(args.input, mat_key=args.mat_key, layout=args.layout)
    output = args.output or args.input.with_name(f"{args.input.stem}_cube.png")
    print(render_cube(data, output, bands=args.bands, dpi=args.dpi))


if __name__ == "__main__":
    main()
