"""Train and evaluate TE-GCN on one dataset."""

from argparse import ArgumentParser

from tegcn.__main__ import add_train_arguments, run_cli


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    add_train_arguments(parser)
    run_cli(parser)
