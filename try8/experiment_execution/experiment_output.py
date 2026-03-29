import csv
import os


def export_data(file, iteration, row, value):
    row_map = {
        "gt_vector": 1,
        "gt_route": 2,
        "agg_vector": 3,
        "agg_route": 4,
        "best_vector": 5,
        "RMSE": 6
    }

    if row not in row_map:
        raise ValueError(f"Invalid row name: {row}")

    # Initialize file if it doesn't exist
    if not os.path.exists(file):
        data = [
            ["iterations"],
            ["gt_vector"],
            ["gt_route"],
            ["agg_vector"],
            ["agg_route"],
            ["best_vector"],
            ["RMSE"],
        ]
    else:
        with open(file, "r", newline="") as f:
            data = list(csv.reader(f))

    header = data[0]

    # 🔹 Add new iteration columns if needed
    while len(header) <= iteration:
        header.append(str(len(header)))  # next iteration number

        # Expand all rows to match new column
        for i in range(1, len(data)):
            data[i].append("")

    # Get indices
    row_idx = row_map[row]
    col_idx = iteration  # col 0 = label

    # Write value
    data[row_idx][col_idx] = str(value)

    # Save back
    with open(file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(data)
