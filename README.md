# dataset_viz

The server is running on A6000 1st server at 54482 port. To launch the dataset visualizer, run the following commands:

```bash
uv sync

ssh -L 54482:localhost:54482 A6000 # Forward local port 54482 to remote port 54482. You can also do this using Visual Studio Code.

uv run viz.py --host=127.0.0.1:54482 /mnt/data3/araka/datasets/fractal
```
