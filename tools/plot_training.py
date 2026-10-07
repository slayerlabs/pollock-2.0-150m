#!/usr/bin/env python3
"""Render Pollock loss curves directly from its persistent text log."""

import argparse
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ITERATION_PATTERN = re.compile(
    r'^iter (\d+): loss ([0-9.eE+-]+),'
)
EVALUATION_PATTERN = re.compile(
    r'^step (\d+): train loss ([0-9.eE+-]+), val loss ([0-9.eE+-]+)'
)


def parse_log(path):
    training = []
    train_eval = []
    validation = []
    with Path(path).open(encoding='utf-8', errors='replace') as log:
        for line in log:
            iteration_match = ITERATION_PATTERN.match(line)
            if iteration_match:
                training.append(
                    (int(iteration_match.group(1)), float(iteration_match.group(2)))
                )
                continue
            evaluation_match = EVALUATION_PATTERN.match(line)
            if evaluation_match:
                step = int(evaluation_match.group(1))
                train_eval.append((step, float(evaluation_match.group(2))))
                validation.append((step, float(evaluation_match.group(3))))
    return training, train_eval, validation


def _font(size, bold=False):
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()


def render_plot(
    training,
    train_eval,
    validation,
    output_path,
    include_train_eval=False,
):
    all_points = training + train_eval + validation
    if not all_points:
        raise ValueError('the log contains no loss measurements')

    width, height = 1600, 900
    left, top, right, bottom = 115, 100, 50, 100
    plot_width = width - left - right
    plot_height = height - top - bottom
    image = Image.new('RGB', (width, height), '#f7f5ef')
    draw = ImageDraw.Draw(image)

    title_font = _font(32, bold=True)
    label_font = _font(19)
    tick_font = _font(16)
    legend_font = _font(18, bold=True)

    x_max = max(step for step, _ in all_points)
    x_max = max(x_max, 1)
    losses = [loss for _, loss in all_points if math.isfinite(loss)]
    y_min = min(losses)
    y_max = max(losses)
    padding = max((y_max - y_min) * 0.08, 0.05)
    y_min = max(0.0, y_min - padding)
    y_max += padding

    def position(point):
        step, loss = point
        x = left + step / x_max * plot_width
        y = top + (y_max - loss) / (y_max - y_min) * plot_height
        return round(x), round(y)

    grid_color = '#d8d5cc'
    axis_color = '#353535'
    for index in range(7):
        fraction = index / 6
        x = round(left + fraction * plot_width)
        step = round(fraction * x_max)
        draw.line((x, top, x, top + plot_height), fill=grid_color, width=1)
        text = f'{step:,}'
        bbox = draw.textbbox((0, 0), text, font=tick_font)
        draw.text(
            (x - (bbox[2] - bbox[0]) / 2, top + plot_height + 15),
            text,
            fill=axis_color,
            font=tick_font,
        )
    for index in range(7):
        fraction = index / 6
        y = round(top + fraction * plot_height)
        loss = y_max - fraction * (y_max - y_min)
        draw.line((left, y, left + plot_width, y), fill=grid_color, width=1)
        text = f'{loss:.2f}'
        bbox = draw.textbbox((0, 0), text, font=tick_font)
        draw.text(
            (left - (bbox[2] - bbox[0]) - 15, y - 9),
            text,
            fill=axis_color,
            font=tick_font,
        )

    draw.rectangle(
        (left, top, left + plot_width, top + plot_height),
        outline=axis_color,
        width=2,
    )

    series = [('train loss', training, '#6386a8', 3, False)]
    if include_train_eval:
        series.append(('fixed train-eval', train_eval, '#d48735', 5, True))
    series.append(('val loss', validation, '#b83f4e', 5, True))
    for _, points, color, line_width, markers in series:
        coordinates = [position(point) for point in points]
        if len(coordinates) >= 2:
            draw.line(coordinates, fill=color, width=line_width, joint='curve')
        if markers:
            for x, y in coordinates:
                draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=color)

    draw.text((left, 35), 'Training curves', fill='#202020', font=title_font)
    generated = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    latest_validation = validation[-1] if validation else None
    validation_summary = (
        f'latest val {latest_validation[1]:.4f} @ step {latest_validation[0]:,} | '
        if latest_validation
        else ''
    )
    subtitle = (
        f'latest train step {x_max:,} | {validation_summary}generated {generated}'
    )
    draw.text((left, 73), subtitle, fill='#606060', font=label_font)

    if latest_validation:
        point_x, point_y = position(latest_validation)
        annotation = (
            f'val loss {latest_validation[1]:.4f} '
            f'@ step {latest_validation[0]:,}'
        )
        text_bbox = draw.textbbox((0, 0), annotation, font=legend_font)
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]
        box_x = point_x + 16
        if box_x + text_width + 24 > left + plot_width:
            box_x = point_x - text_width - 40
        box_y = max(top + 10, point_y - text_height - 38)
        draw.rounded_rectangle(
            (
                box_x,
                box_y,
                box_x + text_width + 24,
                box_y + text_height + 18,
            ),
            radius=8,
            fill='#fffaf2',
            outline='#b83f4e',
            width=2,
        )
        draw.text(
            (box_x + 12, box_y + 7),
            annotation,
            fill='#8f2636',
            font=legend_font,
        )

    x_label = 'optimizer step'
    x_bbox = draw.textbbox((0, 0), x_label, font=label_font)
    draw.text(
        (left + (plot_width - (x_bbox[2] - x_bbox[0])) / 2, height - 42),
        x_label,
        fill=axis_color,
        font=label_font,
    )
    draw.text((28, top + plot_height / 2 - 10), 'loss', fill=axis_color, font=label_font)

    legend_x = left + plot_width - 245
    legend_y = top + 20
    for name, _, color, _, markers in series:
        y = legend_y + 34
        draw.line((legend_x, y, legend_x + 38, y), fill=color, width=5)
        if markers:
            draw.ellipse((legend_x + 13, y - 6, legend_x + 25, y + 6), fill=color)
        draw.text((legend_x + 50, y - 11), name, fill='#303030', font=legend_font)
        legend_y += 38

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + '.tmp')
    image.save(temporary_path, format='PNG')
    os.replace(temporary_path, output_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        'log',
        nargs='?',
        default='out-training/train.log',
    )
    parser.add_argument('-o', '--output')
    parser.add_argument(
        '--include-train-eval',
        action='store_true',
        help='include the fixed representative train-eval series',
    )
    args = parser.parse_args()

    log_path = Path(args.log)
    output_path = (
        Path(args.output) if args.output else log_path.with_name('training-curves.png')
    )
    training, train_eval, validation = parse_log(log_path)
    render_plot(
        training,
        train_eval,
        validation,
        output_path,
        include_train_eval=args.include_train_eval,
    )
    latest_validation = validation[-1] if validation else None
    validation_text = (
        f'; latest val {latest_validation[1]:.4f} at step {latest_validation[0]:,}'
        if latest_validation
        else ''
    )
    train_eval_text = (
        f', {len(train_eval)} train-eval' if args.include_train_eval else ''
    )
    print(
        f'wrote {output_path} with {len(training)} training'
        f'{train_eval_text} and {len(validation)} validation points'
        f'{validation_text}'
    )


if __name__ == '__main__':
    main()
