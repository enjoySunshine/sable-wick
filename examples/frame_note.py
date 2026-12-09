import numpy as np
from tinygrad import Tensor
from tinygrad.nn.onnx import get_onnx_ops

Resize = get_onnx_ops()["Resize"]
row = Tensor([1, 2, 3, 4]).float().reshape(1, 1, 1, 4)
odd = Tensor([1, 3, 5, 7, 9]).float().reshape(1, 1, 1, 5)
frame = Tensor(np.arange(1, 17, dtype=np.float32).reshape(1, 1, 4, 4))

def show(name, values):
    print(name, " ".join(f"{float(v):.7f}" for v in np.array(values).reshape(-1)))

def attempt(name, fn):
    try:
        show(name, fn())
    except Exception as e:
        line = str(e).splitlines()
        print(name, type(e).__name__, line[0] if line else "")

show("原粗", row.interpolate((1, 2), mode="linear").numpy())
show("原放大", row.interpolate((1, 8), mode="linear").numpy())
show("原画面", frame.interpolate((2, 2), mode="linear").numpy())
attempt("对中粗", lambda: row.interpolate((1, 2), mode="linear", antialias=True).numpy())
attempt("对中放大", lambda: row.interpolate((1, 8), mode="linear", antialias=True).numpy())
attempt("对中画面", lambda: frame.interpolate((2, 2), mode="linear", antialias=True).numpy())
attempt("五格对中", lambda: odd.interpolate((1, 2), mode="linear", antialias=True).numpy())

def graded():
    src = Tensor([1, 2, 3, 4]).float()
    out = src.reshape(1, 1, 1, 4).interpolate((1, 2), mode="linear", antialias=True)
    out.sum().backward()
    return src.grad.numpy()

attempt("梯度", graded)
attempt("贴边粗", lambda: Resize(row, None, None, [1, 1, 1, 2], mode="linear", antialias=1).numpy())
attempt("贴边画面", lambda: Resize(frame, None, None, [1, 1, 2, 2], mode="linear", antialias=1).numpy())
attempt("五格贴边", lambda: Resize(odd, None, None, [1, 1, 1, 2], mode="linear", antialias=1).numpy())
attempt("立方", lambda: Resize(row, None, None, [1, 1, 1, 8], mode="cubic").numpy())
