import argparse
import math

import torch


class Difference:
    def __init__(self):
        self.max_abs = 0.0
        self.difference_squared = 0.0
        self.reference_squared = 0.0
        self.tensor_values = 0
        self.non_tensor_mismatches = []

    def add(self, left, right, path='root'):
        if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
            if left.shape != right.shape or left.dtype != right.dtype:
                self.non_tensor_mismatches.append(
                    f'{path}: tensor metadata {left.shape}/{left.dtype} != '
                    f'{right.shape}/{right.dtype}'
                )
                return
            left = left.detach().double()
            right = right.detach().double()
            delta = left - right
            if delta.numel():
                self.max_abs = max(self.max_abs, delta.abs().max().item())
                self.difference_squared += delta.square().sum().item()
                self.reference_squared += left.square().sum().item()
                self.tensor_values += delta.numel()
            return
        if isinstance(left, dict) and isinstance(right, dict):
            if left.keys() != right.keys():
                self.non_tensor_mismatches.append(
                    f'{path}: keys {left.keys()} != {right.keys()}'
                )
                return
            for key in left:
                self.add(left[key], right[key], f'{path}.{key}')
            return
        if isinstance(left, (list, tuple)) and isinstance(right, type(left)):
            if len(left) != len(right):
                self.non_tensor_mismatches.append(
                    f'{path}: lengths {len(left)} != {len(right)}'
                )
                return
            for index, (left_item, right_item) in enumerate(zip(left, right)):
                self.add(left_item, right_item, f'{path}[{index}]')
            return
        if left != right:
            self.non_tensor_mismatches.append(f'{path}: {left!r} != {right!r}')

    @property
    def l2(self):
        return math.sqrt(self.difference_squared)

    @property
    def relative_l2(self):
        denominator = math.sqrt(self.reference_squared)
        return self.l2 / denominator if denominator else 0.0


def report(name, difference):
    print(
        f'{name}: values={difference.tensor_values:,} '
        f'max_abs={difference.max_abs:.9e} l2={difference.l2:.9e} '
        f'relative_l2={difference.relative_l2:.9e} '
        f'non_tensor_mismatches={len(difference.non_tensor_mismatches)}'
    )
    for mismatch in difference.non_tensor_mismatches:
        print(f'  {mismatch}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('left')
    parser.add_argument('right')
    args = parser.parse_args()

    left = torch.load(args.left, map_location='cpu', weights_only=False)
    right = torch.load(args.right, map_location='cpu', weights_only=False)

    print(
        'metadata:',
        f"iter={left['iter_num']}/{right['iter_num']}",
        f"tokens={left['tokens_processed']}/{right['tokens_processed']}",
        f"loader_equal={left.get('train_loader') == right.get('train_loader')}",
        f"best_val_loss={left['best_val_loss']:.9e}/{right['best_val_loss']:.9e}",
    )
    model_difference = Difference()
    model_difference.add(left['model'], right['model'])
    report('model', model_difference)

    optimizer_difference = Difference()
    optimizer_difference.add(left['optimizers'], right['optimizers'])
    report('optimizers', optimizer_difference)


if __name__ == '__main__':
    main()
