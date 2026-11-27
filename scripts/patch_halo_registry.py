"""Add ``halo_shop`` to Halo's environment registry, in place, inside a training image.

Why: a Halo training run builds the environment inside each Ray worker process, and those workers only know the
names that ``halo/environments/registry.py`` registers when it is imported (Halo
agent-docs/training-methods/async-grpo/environments/custom.md, "Register it"). Calling ``halo_shop.env.register()``
from a launch script is not enough. This script appends two lines to the END of that file, so every process that
imports the registry (the trainer, its startup probe, every Ray worker) also registers ``halo_shop``.

    python scripts/patch_halo_registry.py /workspace/halo/environments/registry.py

It refuses to patch a file that does not look like Halo v1.3's registry, and running it twice changes nothing.
The appended import is not wrapped in try/except on purpose: if ``halo_shop`` cannot be imported, every import of
the registry fails loudly instead of the run starting and failing each rollout with "Unknown environment type".
"""

from __future__ import annotations

import sys
from pathlib import Path

MARKER = "# --- halo-shop: register the halo_shop environment (scripts/patch_halo_registry.py) ---"
BLOCK = (
    "\n\n" + MARKER + "\n"
    "from halo_shop.env import register as _halo_shop_register  # noqa: E402\n"
    "\n"
    "_halo_shop_register()\n"
)
# The last statement of Halo v1.3.0rc2's registry.py; appending after it means the built-ins are already registered.
ANCHOR = "\n_register_builtins()\n"


def patch(path: Path) -> bool:
    """Return True if the file was changed, False if it already carried the block."""
    text = path.read_text()
    if MARKER in text:
        return False
    if "def register_environment(" not in text or not text.endswith(ANCHOR):
        raise SystemExit(
            "%s does not look like Halo v1.3's environment registry (no register_environment, or the file does not "
            "end with _register_builtins()). Not patching; check the Halo version in the image." % path)
    path.write_text(text + BLOCK)
    return True


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: python scripts/patch_halo_registry.py <path to halo/environments/registry.py>")
        return 2
    changed = patch(Path(argv[0]))
    print("patched %s" % argv[0] if changed else "%s already registers halo_shop" % argv[0])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
