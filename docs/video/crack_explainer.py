"""
Explainer video for the crack-detection CNN, animated with 3b1b's ManimGL.

Every number on screen comes from FP.ipynb (dataset sizes, layer shapes,
training history, confusion matrix) or app.py (the 0.98 threshold).

Render from this folder:

    uv run --python 3.12 --with manimgl --with 'setuptools<81' \
        manimgl crack_explainer.py CrackExplainer -w --hd

The film lands in ./videos/CrackExplainer.mp4.
"""
from pathlib import Path

import numpy as np
from PIL import Image

from manimlib import *

HERE = Path(__file__).resolve().parent
CRACK_IMG = str(HERE / "assets" / "crack.png")
INTACT_IMG = str(HERE / "assets" / "intact.png")

BG = "#0e1116"
FONT = "Avenir Next"
MONO = "Menlo"
CRACK_C = "#ff6b5b"
INTACT_C = "#4fd1a1"
ACCENT = "#f5c451"
BLUE_C = "#58a6ff"
DIM = "#8b949e"
GRID_LINE = "#30363d"

# From FP.ipynb, cell 41 (model.fit history)
TRAIN_ACC = [0.9226, 0.9800, 0.9823, 0.9855, 0.9857, 0.9877, 0.9869, 0.9890, 0.9887, 0.9904]
VAL_ACC = [0.9851, 0.9826, 0.9876, 0.9847, 0.9870, 0.9872, 0.9890, 0.9886, 0.9893, 0.9906]
# From FP.ipynb, cell 53 (confusion matrix at pred > 0.98)
CONFUSION = [[3995, 5], [105, 3895]]


def txt(s, size=36, color=WHITE, **kw):
    # ManimGL 1.7 ignores Text(color=...), so colour is applied afterwards
    return Text(s, font=FONT, font_size=size, **kw).set_color(color)


def mono(s, size=24, color=WHITE, **kw):
    return Text(s, font=MONO, font_size=size, **kw).set_color(color)


def cell_grid(values, cell, fill_fn, label_fn=None, font_size=18):
    """A grid of squares (and optional number labels) for a 2D array."""
    rows, cols = values.shape
    squares = VGroup()
    labels = VGroup()
    for r in range(rows):
        for c in range(cols):
            fill, ink = fill_fn(values[r, c])
            sq = Square(side_length=cell)
            sq.set_stroke(GRID_LINE, 1.5).set_fill(fill, 1)
            sq.move_to(np.array([c * cell, -r * cell, 0]))
            squares.add(sq)
            if label_fn is not None:
                labels.add(mono(label_fn(values[r, c]), font_size, ink).move_to(sq))
    group = VGroup(squares, labels)
    group.center()
    return group


def grey_fill(lo, hi):
    def fn(v):
        t = float(np.clip((v - lo) / (hi - lo), 0, 1))
        fill = interpolate_color("#16191e", "#d8dde3", t)
        ink = BLACK if t > 0.55 else WHITE
        return fill, ink
    return fn


def section_title(s):
    return txt(s, 40).to_edge(UP, buff=0.45)


class CrackExplainer(Scene):
    default_camera_config = dict(background_color=BG)

    def construct(self):
        self.intro()
        self.problem()
        self.pixels()
        self.augmentation()
        self.convolution()
        self.pooling()
        self.architecture()
        self.decision()
        self.training()
        self.results()
        self.outro()

    def clear_all(self, run_time=0.6):
        if self.mobjects:
            self.play(*map(FadeOut, self.mobjects), run_time=run_time)

    # 1. Title
    def intro(self):
        title = txt("Crack Detection", 76)
        sub = txt("How a small CNN tells a cracked surface from an intact one", 30, DIM)
        sub.next_to(title, DOWN, buff=0.4)
        self.play(Write(title), run_time=1.4)
        self.play(FadeIn(sub, shift=0.3 * UP))
        self.wait(1.2)
        self.clear_all()

    # 2. The task and the data
    def problem(self):
        head = section_title("The task: one photo in, one verdict out")
        crack = ImageMobject(CRACK_IMG, height=3.2).move_to(3 * LEFT + 0.4 * UP)
        intact = ImageMobject(INTACT_IMG, height=3.2).move_to(3 * RIGHT + 0.4 * UP)
        crack_lbl = txt("cracked", 32, CRACK_C).next_to(crack, DOWN, buff=0.25)
        intact_lbl = txt("intact", 32, INTACT_C).next_to(intact, DOWN, buff=0.25)
        size_lbl = mono("227 × 227 px", 22, DIM).next_to(crack, UP, buff=0.2)

        self.play(FadeIn(head))
        self.play(FadeIn(crack, shift=0.3 * RIGHT), FadeIn(intact, shift=0.3 * LEFT))
        self.play(Write(crack_lbl), Write(intact_lbl), FadeIn(size_lbl))
        self.wait(0.8)

        # Dataset split bar: 32,000 train / 8,000 test
        bar_w = 9
        train = Rectangle(bar_w * 0.8, 0.45).set_fill(BLUE_C, 0.85).set_stroke(width=0)
        test = Rectangle(bar_w * 0.2, 0.45).set_fill(ACCENT, 0.85).set_stroke(width=0)
        bar = VGroup(train, test).arrange(RIGHT, buff=0.04).to_edge(DOWN, buff=0.9)
        train_lbl = txt("32,000 train", 24, BLACK).move_to(train)
        test_lbl = txt("8,000 test", 22, BLACK).move_to(test)
        total = txt("40,000 images, half cracked, half intact", 26, DIM).next_to(bar, UP, buff=0.2)
        self.play(
            Group(crack, intact, crack_lbl, intact_lbl, size_lbl).animate.shift(0.35 * UP),
            run_time=0.6,
        )
        self.play(GrowFromEdge(train, LEFT), GrowFromEdge(test, RIGHT), FadeIn(total))
        self.play(FadeIn(train_lbl), FadeIn(test_lbl))
        self.wait(1.6)
        self.clear_all()

    # 3. An image is a grid of numbers
    def pixels(self):
        head = section_title("To the model, a photo is a grid of numbers")
        photo = ImageMobject(CRACK_IMG, height=4.4).move_to(4.2 * LEFT + 0.3 * DOWN)
        grey = np.array(Image.open(CRACK_IMG).convert("L").resize((8, 8), Image.BOX))
        grid = cell_grid(grey, 0.62, grey_fill(90, 140), lambda v: str(int(v)), 17)
        grid.move_to(2.6 * RIGHT + 0.3 * DOWN)
        squares, labels = grid
        arrow = Arrow(photo.get_right(), grid.get_left(), buff=0.3).set_color(DIM)
        note = txt("each cell: average brightness of a 28 × 28 patch", 22, DIM)
        note.next_to(grid, DOWN, buff=0.3)

        self.play(FadeIn(head), FadeIn(photo))
        self.play(GrowArrow(arrow), LaggedStartMap(FadeIn, squares, lag_ratio=0.01), run_time=1.2)
        self.play(LaggedStartMap(FadeIn, labels, lag_ratio=0.01), FadeIn(note), run_time=1.2)
        self.wait(0.8)

        count = mono("227 × 227 × 3 = 154,587 numbers per photo", 26, ACCENT)
        count.to_edge(DOWN, buff=0.35)
        self.play(FadeOut(note), Write(count))
        self.wait(0.8)

        scaled = VGroup(*(
            mono(f"{grey.flat[i] / 255:.2f}", 15, lbl.get_color()).move_to(lbl)
            for i, lbl in enumerate(labels)
        ))
        rescale = mono("÷ 255  →  every value between 0 and 1", 26, ACCENT).move_to(count)
        self.play(
            LaggedStart(*(Transform(a, b) for a, b in zip(labels, scaled)), lag_ratio=0.01),
            FadeTransform(count, rescale),
            run_time=1.4,
        )
        self.wait(1.4)
        self.clear_all()

    # 4. Data augmentation
    def augmentation(self):
        head = section_title("Augmentation: show it the same crack many ways")
        self.play(FadeIn(head))

        h = 1.85
        names = ["rotate ±20°", "flip", "zoom 20%", "shift 10%", "shear"]
        slots = [np.array([x, -0.2, 0]) for x in np.linspace(-5.2, 5.2, 5)]
        original = ImageMobject(CRACK_IMG, height=2.6).move_to(0.2 * UP)
        self.play(FadeIn(original, scale=0.9))
        self.wait(0.4)

        copies = []
        for slot in slots:
            img = ImageMobject(CRACK_IMG, height=h).move_to(slot)
            copies.append(img)
        rot, flip, zoom, shift, shear = copies
        self.play(
            *(TransformFromCopy(original, c) for c in copies),
            FadeOut(original),
            run_time=1.0,
        )
        frames = Group(*(
            Square(h).set_stroke(GRID_LINE, 2).move_to(s) for s in slots
        ))
        lbls = VGroup(*(
            txt(n, 24, DIM).next_to(f, DOWN, buff=0.3) for n, f in zip(names, frames)
        ))
        self.add(frames)
        self.play(
            rot.animate.rotate(20 * DEGREES),
            flip.animate.stretch(-1, 0),
            zoom.animate.scale(1.2),
            shift.animate.shift(0.1 * h * RIGHT + 0.1 * h * UP),
            shear.animate.apply_matrix([[1, 0.2], [0, 1]]),
            LaggedStartMap(FadeIn, lbls, lag_ratio=0.15),
            run_time=1.6,
        )
        note = txt("random variations each epoch, so it learns cracks, not specific photos", 24, DIM)
        note.to_edge(DOWN, buff=0.6)
        self.play(FadeIn(note))
        self.wait(2.0)
        self.clear_all()

    # 5. Convolution
    def convolution(self):
        head = section_title("Convolution: slide a small filter, score the match")
        self.play(FadeIn(head))

        inp = np.eye(7, dtype=int)  # a dark diagonal crack on a light surface
        kernel = np.array([[1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
        out = np.array([
            [int((inp[r:r + 3, c:c + 3] * kernel).sum()) for c in range(5)]
            for r in range(5)
        ])
        self.conv_out = out

        cell = 0.55
        in_grid = cell_grid(
            inp, cell,
            lambda v: ("#1b1f24", WHITE) if v else ("#c9d1d9", BLACK),
            lambda v: str(int(v)), 18,
        ).move_to(4.3 * LEFT + 0.5 * DOWN)
        in_sq, _ = in_grid
        in_lbl = txt("input (1 = dark)", 22, DIM).next_to(in_grid, DOWN, buff=0.25)

        k_grid = cell_grid(
            kernel, cell,
            lambda v: (BLUE_C, BLACK) if v > 0 else ("#2d333b", WHITE),
            lambda v: f"{v:+d}".replace("+", ""), 18,
        ).move_to(0.6 * UP)
        k_lbl = txt("3 × 3 filter", 22, DIM).next_to(k_grid, DOWN, buff=0.25)

        out_sq = VGroup()
        for r in range(5):
            for c in range(5):
                sq = Square(cell).set_stroke(GRID_LINE, 1.5).set_fill(BG, 1)
                sq.move_to(np.array([c * cell, -r * cell, 0]))
                out_sq.add(sq)
        out_sq.center().move_to(4.3 * RIGHT + 0.5 * DOWN)
        out_lbl = txt("feature map", 22, DIM).next_to(out_sq, DOWN, buff=0.25)

        self.play(FadeIn(in_grid), FadeIn(in_lbl))
        self.play(FadeIn(k_grid), FadeIn(k_lbl), FadeIn(out_sq), FadeIn(out_lbl))

        def window_center(r, c):
            return in_sq[(r + 1) * 7 + (c + 1)].get_center()

        win = Square(3 * cell).set_stroke(ACCENT, 5).move_to(window_center(0, 0))
        self.play(ShowCreation(win))

        sum_text = None
        out_nums = VGroup()

        def value_style(v):
            if v > 0:
                return interpolate_color(BG, BLUE_C, v / 3)
            if v < 0:
                return interpolate_color(BG, CRACK_C, min(1, -v / 4) * 0.6)
            return "#1a1f26"

        for idx in range(25):
            r, c = divmod(idx, 5)
            v = out[r, c]
            slow = idx < 3
            target = out_sq[idx]
            num = mono(str(v), 18, WHITE).move_to(target)
            out_nums.add(num)
            if slow:
                new_sum = mono(f"Σ pixel × weight = {v}", 24, ACCENT)
                new_sum.next_to(k_lbl, DOWN, buff=0.45)
                self.play(
                    win.animate.move_to(window_center(r, c)),
                    Transform(sum_text, new_sum) if sum_text else FadeIn(new_sum),
                    run_time=0.7,
                )
                if sum_text is None:
                    sum_text = new_sum
                self.play(
                    TransformFromCopy(sum_text, num),
                    target.animate.set_fill(value_style(v), 1),
                    run_time=0.6,
                )
                self.wait(0.3)
            else:
                self.play(
                    win.animate.move_to(window_center(r, c)),
                    FadeIn(num),
                    target.animate.set_fill(value_style(v), 1),
                    run_time=0.16,
                )
        self.play(FadeOut(win), FadeOut(sum_text))
        hot = txt("high score where the\npattern lines up", 24, BLUE_C, alignment="CENTER")
        hot.next_to(k_lbl, DOWN, buff=0.45)
        self.play(FadeIn(hot))
        self.wait(1.0)

        # ReLU
        relu = mono("ReLU: max(0, x)", 26, ACCENT).move_to(hot)
        self.play(FadeTransform(hot, relu))
        anims = []
        for idx in range(25):
            r, c = divmod(idx, 5)
            if out[r, c] < 0:
                anims.append(Transform(out_nums[idx], mono("0", 18, WHITE).move_to(out_sq[idx])))
                anims.append(out_sq[idx].animate.set_fill("#1a1f26", 1))
        self.play(*anims, run_time=1.0)
        learned = txt(
            "This filter is hand-made for the demo. The CNN learns its own:\n"
            "32 filters in layer 1, then 64 and 64.",
            22, DIM, alignment="CENTER",
        ).to_edge(DOWN, buff=0.35)
        self.play(FadeIn(learned))
        self.wait(2.2)
        self.clear_all()

    # 6. Max pooling
    def pooling(self):
        head = section_title("Max-pool 2 × 2: keep the strongest response")
        self.play(FadeIn(head))
        fm = np.maximum(self.conv_out[:4, :4], 0)
        cell = 0.8
        grid = cell_grid(
            fm, cell,
            lambda v: (interpolate_color("#1a1f26", BLUE_C, v / 3), WHITE),
            lambda v: str(int(v)), 24,
        ).move_to(3 * LEFT + 0.3 * DOWN)
        squares, labels = grid
        pooled_vals = fm.reshape(2, 2, 2, 2).max(axis=(1, 3))
        pooled = cell_grid(
            pooled_vals, cell,
            lambda v: (interpolate_color("#1a1f26", BLUE_C, v / 3), WHITE),
            lambda v: str(int(v)), 24,
        ).move_to(3 * RIGHT + 0.3 * DOWN)
        arrow = Arrow(grid.get_right(), pooled.get_left(), buff=0.4).set_color(DIM)
        self.play(FadeIn(grid))

        colors = [BLUE_C, ACCENT, INTACT_C, CRACK_C]
        boxes = VGroup()
        for i, (br, bc) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
            block = VGroup(*(squares[(2 * br + dr) * 4 + 2 * bc + dc] for dr in (0, 1) for dc in (0, 1)))
            boxes.add(SurroundingRectangle(block, buff=0.0).set_stroke(colors[i], 5))
        self.play(LaggedStartMap(ShowCreation, boxes, lag_ratio=0.2), GrowArrow(arrow))
        for i in range(4):
            pooled[0][i].set_stroke(colors[i], 5)
        self.play(
            LaggedStart(*(TransformFromCopy(boxes[i], pooled[0][i]) for i in range(4)), lag_ratio=0.2),
            FadeIn(pooled[1]),
            run_time=1.2,
        )
        note = txt("Half the width, half the height. Repeat conv + pool three times.", 24, DIM)
        note.to_edge(DOWN, buff=0.6)
        self.play(FadeIn(note))
        self.wait(1.8)
        self.clear_all()

    # 7. The full network
    def architecture(self):
        head = section_title("The whole network")
        self.play(FadeIn(head))

        # (kind, shape label, spatial size, channels)
        layers = [
            ("input", "227×227\n×3", 227, 3),
            ("conv", "225×225\n×32", 225, 32),
            ("pool", "112×112\n×32", 112, 32),
            ("conv", "110×110\n×64", 110, 64),
            ("pool", "55×55\n×64", 55, 64),
            ("conv", "53×53\n×64", 53, 64),
            ("pool", "26×26\n×64", 26, 64),
        ]
        kind_color = {"input": DIM, "conv": BLUE_C, "pool": INTACT_C}
        blocks = VGroup()
        for kind, _, size, ch in layers:
            h = 0.5 + 3.0 * size / 227
            w = 0.18 + 0.011 * ch
            blk = Rectangle(w, h).set_stroke(kind_color[kind], 2).set_fill(kind_color[kind], 0.35)
            blocks.add(blk)
        flat = Rectangle(0.16, 3.4).set_stroke(ACCENT, 2).set_fill(ACCENT, 0.35)
        dense = Rectangle(0.16, 1.6).set_stroke(ACCENT, 2).set_fill(ACCENT, 0.35)
        out = Circle(radius=0.28).set_stroke(CRACK_C, 3).set_fill(CRACK_C, 0.4)
        blocks.add(flat, dense, out)
        blocks.arrange(RIGHT, buff=0.42, aligned_edge=ORIGIN)
        dense.shift(0.45 * RIGHT)
        out.shift(0.9 * RIGHT)
        blocks.move_to(0.35 * UP)

        kinds = [k for k, *_ in layers] + ["flatten", "dense", "sigmoid"]
        shapes = [s for _, s, *_ in layers] + ["43,264", "128\nReLU", "1"]
        colors = [kind_color[k] for k, *_ in layers] + [ACCENT, ACCENT, CRACK_C]
        top = VGroup()
        bottom = VGroup()
        for blk, k, s, col in zip(blocks, kinds, shapes, colors):
            top.add(txt(k, 20, col).next_to(blk, UP, buff=0.2))
            bottom.add(mono(s, 15, WHITE, alignment="CENTER").next_to(blk, DOWN, buff=0.2))
        # align labels on common baselines
        y_top = max(t.get_y() for t in top)
        for t in top:
            t.set_y(y_top)
        y_bot = min(b.get_top()[1] for b in bottom)
        for b in bottom:
            b.shift((y_bot - b.get_top()[1]) * UP)

        self.play(
            LaggedStart(*(
                AnimationGroup(FadeIn(b, shift=0.2 * RIGHT), FadeIn(t), FadeIn(s))
                for b, t, s in zip(blocks, top, bottom)
            ), lag_ratio=0.25),
            run_time=3.2,
        )
        dropout = txt("dropout 0.5\n(training)", 15, DIM, alignment="CENTER")
        dropout.next_to(bottom[-2], DOWN, buff=0.15)
        self.play(FadeIn(dropout))
        self.wait(0.8)

        params = VGroup(
            mono("3 conv layers      56,320 weights", 22, BLUE_C),
            mono("dense 43,264→128   5,537,920 weights", 22, ACCENT),
            mono("output               129 weights", 22, CRACK_C),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.14).to_edge(DOWN, buff=0.35)
        self.play(LaggedStartMap(FadeIn, params, lag_ratio=0.3), run_time=1.2)
        self.play(FlashAround(params[1], color=ACCENT), Indicate(dense, color=ACCENT))
        verdict = txt("99% of the 5.6 M weights sit in that one dense layer", 24, ACCENT)
        verdict.move_to(params)
        self.wait(1.0)
        self.play(FadeTransform(params, verdict))
        self.wait(1.6)
        self.clear_all()

    # 8. Sigmoid and the threshold
    def decision(self):
        head = section_title("One number out: the probability of a crack")
        self.play(FadeIn(head))
        axes = Axes(
            x_range=(-8, 8, 2), y_range=(0, 1, 0.25),
            width=9, height=4.2,
            axis_config=dict(stroke_color=DIM),
        ).move_to(0.4 * DOWN)
        axes.add_coordinate_labels(
            x_values=[], y_values=[0, 0.5, 1], excluding=[],
            num_decimal_places=1, font_size=20,
        )
        sigmoid = axes.get_graph(lambda x: 1 / (1 + np.exp(-x)), x_range=(-8, 8))
        sigmoid.set_stroke(WHITE, 4)
        x_lbl = txt("evidence of a crack (pre-sigmoid score)", 20, DIM).next_to(axes, DOWN, buff=0.2)
        self.play(ShowCreation(axes), FadeIn(x_lbl))
        self.play(ShowCreation(sigmoid), run_time=1.4)

        y_thr = 0.98
        x_thr = np.log(y_thr / (1 - y_thr))
        thr_line = DashedLine(axes.c2p(-8, y_thr), axes.c2p(8, y_thr)).set_stroke(ACCENT, 3)
        thr_lbl = mono("0.98", 22, ACCENT).next_to(thr_line, LEFT, buff=0.15)
        self.play(ShowCreation(thr_line), FadeIn(thr_lbl))

        crack_part = axes.get_graph(lambda x: 1 / (1 + np.exp(-x)), x_range=(x_thr, 8))
        crack_part.set_stroke(CRACK_C, 7)
        safe_part = axes.get_graph(lambda x: 1 / (1 + np.exp(-x)), x_range=(-8, x_thr))
        safe_part.set_stroke(INTACT_C, 7)
        crack_txt = txt("cracked", 28, CRACK_C).next_to(axes.c2p(6.2, 0.98), UP, buff=0.15)
        safe_txt = txt("intact", 28, INTACT_C).move_to(axes.c2p(-4.8, 0.32))
        self.play(ShowCreation(safe_part), FadeIn(safe_txt), run_time=0.9)
        self.play(ShowCreation(crack_part), FadeIn(crack_txt), run_time=0.7)
        note = txt("A crack is reported only when the model is at least 98% sure.", 24, WHITE)
        note.to_edge(DOWN, buff=0.25)
        self.play(FadeOut(x_lbl), FadeIn(note))
        self.wait(2.0)
        self.clear_all()

    # 9. Training curve
    def training(self):
        head = section_title("Training: 10 epochs, Adam, binary cross-entropy")
        self.play(FadeIn(head))
        axes = Axes(
            x_range=(0, 10, 1), y_range=(0, 10, 2),
            width=9.5, height=4.4,
            axis_config=dict(stroke_color=DIM),
        ).move_to(0.5 * DOWN + 0.4 * LEFT)
        # y axis shows accuracy from 90% to 100%; plotted as (accuracy - 0.90) * 100
        x_nums = VGroup(*(
            mono(str(v), 18, WHITE).next_to(axes.c2p(v, 0), DOWN, buff=0.15) for v in range(1, 11)
        ))
        y_nums = VGroup(*(
            mono(f"{90 + v}%", 18, WHITE).next_to(axes.c2p(0, v), LEFT, buff=0.15) for v in range(0, 11, 2)
        ))
        axes.add(x_nums, y_nums)
        x_lbl = txt("epoch", 20, DIM).next_to(axes.x_axis, DOWN, buff=0.5)
        y_lbl = txt("accuracy", 20, DIM).next_to(axes.y_axis, UP, buff=0.15)
        self.play(ShowCreation(axes), FadeIn(x_lbl), FadeIn(y_lbl))

        def curve(values, color):
            pts = [axes.c2p(i + 1, (v - 0.90) * 100) for i, v in enumerate(values)]
            line = VMobject().set_points_as_corners(pts).set_stroke(color, 4)
            dots = VGroup(*(Dot(p, radius=0.06, fill_color=color) for p in pts))
            return line, dots

        tr_line, tr_dots = curve(TRAIN_ACC, BLUE_C)
        va_line, va_dots = curve(VAL_ACC, ACCENT)
        def key(label, color):
            swatch = Line(ORIGIN, 0.45 * RIGHT).set_stroke(color, 5)
            return VGroup(swatch, txt(label, 22).set_color(color)).arrange(RIGHT, buff=0.18)

        legend = VGroup(
            key("train", BLUE_C), key("validation (8,000 unseen)", ACCENT)
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).next_to(axes.c2p(5.5, 3), RIGHT)
        self.play(ShowCreation(tr_line), LaggedStartMap(FadeIn, tr_dots), FadeIn(legend[0]), run_time=1.6)
        self.play(ShowCreation(va_line), LaggedStartMap(FadeIn, va_dots), FadeIn(legend[1]), run_time=1.6)
        final = mono("99.06%", 26, ACCENT).next_to(va_dots[-1], UP, buff=0.2)
        self.play(FadeIn(final, scale=1.3), Indicate(va_dots[-1], color=ACCENT))
        note = txt("final validation accuracy\n(default 0.5 cut-off)", 20, DIM)
        note.next_to(legend, DOWN, buff=0.3, aligned_edge=LEFT)
        self.play(FadeIn(note))
        self.wait(2.0)
        self.clear_all()

    # 10. Confusion matrix at the 0.98 threshold
    def results(self):
        head = section_title("On 8,000 test images, at the 0.98 threshold")
        self.play(FadeIn(head))
        cell_w, cell_h = 2.6, 1.3
        cells = VGroup()
        nums = VGroup()
        for r in range(2):
            for c in range(2):
                good = r == c
                col = INTACT_C if good else CRACK_C
                rect = Rectangle(cell_w, cell_h).set_stroke(GRID_LINE, 2)
                rect.set_fill(col, 0.35 if good else 0.18)
                rect.move_to(np.array([c * cell_w, -r * cell_h, 0]))
                cells.add(rect)
        cells.center().move_to(1.0 * RIGHT + 0.2 * DOWN)
        for i, rect in enumerate(cells):
            r, c = divmod(i, 2)
            n = Integer(0, font_size=44, color=WHITE).move_to(rect)
            nums.add(n)
        col_lbls = VGroup(
            txt("predicted intact", 22, DIM).next_to(cells[0], UP, buff=0.2),
            txt("predicted cracked", 22, DIM).next_to(cells[1], UP, buff=0.2),
        )
        row_lbls = VGroup(
            txt("actually intact", 22, DIM).next_to(cells[0], LEFT, buff=0.3),
            txt("actually cracked", 22, DIM).next_to(cells[2], LEFT, buff=0.3),
        )
        self.play(FadeIn(cells), FadeIn(col_lbls), FadeIn(row_lbls), FadeIn(nums))
        flat = [v for row in CONFUSION for v in row]
        self.play(
            *(ChangeDecimalToValue(n, v) for n, v in zip(nums, flat)),
            run_time=1.6,
        )
        self.wait(0.6)

        fp = txt("5 false alarms", 24, CRACK_C).next_to(cells[1], RIGHT, buff=0.3)
        fn = txt("105 missed cracks", 24, CRACK_C).next_to(cells[2], DOWN, buff=0.25)
        self.play(FadeIn(fp, shift=0.2 * LEFT), Indicate(nums[1], color=CRACK_C))
        self.play(FadeIn(fn, shift=0.2 * UP), Indicate(nums[2], color=CRACK_C))

        stats = mono(
            "accuracy 98.6%   precision 99.9%   recall 97.4%", 24, ACCENT
        ).to_edge(DOWN, buff=0.35)
        self.play(Write(stats))
        self.wait(1.0)
        tradeoff = txt(
            "The strict threshold trades a few missed cracks for almost no false alarms.",
            24, WHITE,
        ).move_to(stats)
        self.play(FadeTransform(stats, tradeoff))
        self.wait(2.2)
        self.clear_all()

    # 11. Outro
    def outro(self):
        title = txt("Try it on your own photos", 52)
        url = mono("huggingface.co/spaces/nottanjune/crack-detection-gradio", 24, BLUE_C)
        credit = txt("Animated with 3b1b/manim", 20, DIM)
        group = VGroup(title, url, credit).arrange(DOWN, buff=0.45)
        crack = ImageMobject(CRACK_IMG, height=1.6).next_to(group, UP, buff=0.5)
        self.play(FadeIn(crack), Write(title))
        self.play(FadeIn(url, shift=0.2 * UP))
        self.play(FadeIn(credit))
        self.wait(2.5)
        self.clear_all(run_time=1.0)
