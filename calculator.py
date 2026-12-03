import tkinter as tk
from tkinter import ttk, messagebox
import ast
import operator

# Safe evaluation of arithmetic expressions using ast
OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}

def eval_expr(node):
    if isinstance(node, ast.Num):  # <number>
        return node.n
    if isinstance(node, ast.BinOp):  # <left> <operator> <right>
        left = eval_expr(node.left)
        right = eval_expr(node.right)
        op_type = type(node.op)
        if op_type in OPERATORS:
            return OPERATORS[op_type](left, right)
        else:
            raise ValueError(f"Unsupported operator: {op_type}")
    if isinstance(node, ast.UnaryOp):  # - <operand>
        operand = eval_expr(node.operand)
        op_type = type(node.op)
        if op_type in OPERATORS:
            return OPERATORS[op_type](operand)
        else:
            raise ValueError(f"Unsupported unary operator: {op_type}")
    raise TypeError(node)

def safe_eval(expr: str):
    """Evaluate a simple arithmetic expression safely.

    Supports +, -, *, /, %, ** and unary minus.
    """
    try:
        node = ast.parse(expr, mode='eval').body
        return eval_expr(node)
    except Exception as e:
        raise ValueError(str(e))

class Calculator(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Simple Calculator")
        self.geometry("300x400")
        self.resizable(False, False)
        self.create_widgets()

    def create_widgets(self):
        self.display = ttk.Entry(self, font=("Helvetica", 20), justify="right")
        self.display.pack(fill="x", padx=10, pady=10, ipady=10)

        btns_frame = ttk.Frame(self)
        btns_frame.pack(expand=True, fill="both")

        buttons = [
            ("7",), ("8",), ("9",), ("/",),
            ("4",), ("5",), ("6",), ("*",),
            ("1",), ("2",), ("3",), ("-",),
            ("0",), (".",), ("=",), ("+",),
            ("C",), ("⌫",),
        ]

        # Grid layout: 5 rows, 4 columns for numbers/operators, extra row for C and backspace
        for i, (text,) in enumerate(buttons):
            btn = ttk.Button(btns_frame, text=text, command=lambda t=text: self.on_button(t))
            row = i // 4
            col = i % 4
            btn.grid(row=row, column=col, sticky="nsew", padx=2, pady=2)

        # Configure grid weight
        for r in range(5):
            btns_frame.rowconfigure(r, weight=1)
        for c in range(4):
            btns_frame.columnconfigure(c, weight=1)

    def on_button(self, char: str):
        if char == "C":
            self.display.delete(0, tk.END)
        elif char == "⌫":
            current = self.display.get()
            self.display.delete(0, tk.END)
            self.display.insert(0, current[:-1])
        elif char == "=":
            expr = self.display.get()
            try:
                result = safe_eval(expr)
                self.display.delete(0, tk.END)
                self.display.insert(0, str(result))
            except Exception as e:
                messagebox.showerror("Error", f"Invalid expression: {e}")
        else:
            self.display.insert(tk.END, char)

if __name__ == "__main__":
    app = Calculator()
    app.mainloop()
