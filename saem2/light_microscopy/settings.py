"""Shared dataset selection for the optional light-microscopy experiments."""

import os
from pathlib import Path


PREFIXES = {"bbbc": "BBBC039v1", "elong": "cell_part_elong", "weak": "cell_part_weak"}


def parse_options(parser, output_pattern, *, membrane=False):
    parser.add_argument("--dataset", required=True, choices=PREFIXES)
    parser.add_argument("--record-train", help="Training record JSON override")
    parser.add_argument("--record-valid", help="Validation record JSON override")
    args = parser.parse_args()
    default_output = output_pattern.format(dataset=args.dataset)
    if args.output is None:
        args.output = default_output

    if membrane:
        # The elongated-cell run continues the initial 12-epoch fit.
        continued = args.dataset == "elong"
        if args.start_epoch is None:
            args.start_epoch = 12 if continued else 0
        if args.max_epoch_num is None:
            args.max_epoch_num = 48 if continued else 12
        if continued and args.start_epoch == 12 and args.restore_model is None:
            args.restore_model = str(Path(args.output) / "epoch_11.pth")
    return args


def records(args):
    root = Path(os.environ.get("SAVEM3_DATA_ROOT", "."))
    prefix = PREFIXES[args.dataset]
    train = args.record_train or str(root / f"{prefix}_train.json")
    valid = args.record_valid or str(root / f"{prefix}_val.json")
    return [{"name": "record_train", "path": train}], [{"name": "record_valid", "path": valid}]
