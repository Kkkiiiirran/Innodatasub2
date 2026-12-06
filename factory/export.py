"""Factory CLI re-export of RL/SFT product pack exporter for PipingFlow."""

from export.exporter import export_product_pack, main

__all__ = ["export_product_pack", "main"]

if __name__ == "__main__":
    main()
