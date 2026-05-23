from enum import Enum

import typer

from data.preprocess import main as preprocess_main
from training.train_vae import train as train_main
from generation.generate import main as generate_main

app = typer.Typer(help="NikqPCG - Deep Learning Pipeline")

class Mode(str, Enum):
    preprocess = "preprocess"
    train = "train"
    generate = "generate"
    full = "full"

@app.command()
def run(mode: Mode = typer.Option(..., "--mode", "-m",help="Pipeline mode")):
    """
    Run project pipeline.
    """

    if mode == Mode.preprocess:
        typer.echo("Running preprocessing...")
        preprocess_main()

    elif mode == Mode.train:
        typer.echo("Training VAE...")
        train_main()

    elif mode == Mode.generate:
        typer.echo("Generating levels...")
        generate_main()

    elif mode == Mode.full:
        typer.echo("Running full pipeline...")

        preprocess_main()
        train_main()
        generate_main()

    typer.echo("Done.")


if __name__ == "__main__":
    app()