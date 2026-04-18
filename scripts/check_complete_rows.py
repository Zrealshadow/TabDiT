"""Check how many rows have no NaN values per imputation task config."""

import argparse
import torch
import numpy as np

from tasks.imputation import ImputationTaskConfig
from scripts.eval_imputation import load_tables


def main():
    parser = argparse.ArgumentParser(description="Check complete rows in imputation tasks")
    parser.add_argument("--task_config", type=str, required=True,
                        help="Path to task config YAML file")
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--max_tables", type=int, default=None)
    args = parser.parse_args()

    task_config = ImputationTaskConfig.load(args.task_config)
    print(f"Task: {task_config}")

    tables = load_tables(task_config, args.max_batches, args.max_tables)
    print(f"Loaded {len(tables)} tables\n")

    total_rows = 0
    total_complete = 0

    for i, table in enumerate(tables):
        # A row is complete if it has no NaN values
        has_nan = torch.isnan(table.X_missing).any(dim=1)  # [N]
        n_complete = (~has_nan).sum().item()
        n_rows = table.num_rows

        total_rows += n_rows
        total_complete += n_complete

        print(f"Table {i:>4d}: {n_complete:>5d}/{n_rows:<5d} complete rows "
              f"({n_complete / n_rows * 100:.1f}%)")

    print(f"\n{'=' * 50}")
    print(f"Total: {total_complete}/{total_rows} complete rows "
          f"({total_complete / total_rows * 100:.1f}%)")


if __name__ == "__main__":
    main()
