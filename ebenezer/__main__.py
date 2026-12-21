"""CLI entrypoint (`python -m ebenezer`) delegating to the native desktop launcher."""

from ebenezer.desktop import main

if __name__ == "__main__":
    raise SystemExit(main())
