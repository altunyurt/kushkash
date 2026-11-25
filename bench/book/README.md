# kushkash benchmark book

Checks the README's measured claims on your GPU, default cache vs kushkash, with pass/fail bars set before each run.
Start with `intro.md`.

- **From a checkout:** `pip install ".[vllm,test]" datasets jupyterlab`, open `bench/book/` in JupyterLab, run the
  chapters in order (or `bash bench/book/run_all.sh`). The notebooks use the checkout they sit in.
- **On Colab:** open a notebook from GitHub (links in the README, section 12); it clones the repository itself.
- Results: `$KK_ROOT/kk_results/` (default `~/kk-bench`, `/content` on Colab), never inside the repository.
- Edit `make_book.py`, then `python bench/book/make_book.py`: the notebooks are generated (do not edit them).
- Render as a book (optional): `pip install "jupyter-book<2" && jupyter-book build bench/book`
