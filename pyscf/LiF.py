from ase.build import bulk
from pyscf.pbc.tools.pyscf_ase import ase_atoms_to_pyscf
import numpy as np
from pyscf.pbc import gto, tools
from pyscf.pbc import dft as cpu_pbcdft
from pyscf.pbc.dft import multigrid as cpu_multi_grid
from pyscf.pbc.grad import rhf as cpu_grad

try:
    from gpu4pyscf.pbc import dft as gpu_pbcdft
    from gpu4pyscf.pbc.dft import multigrid_v2 as gpu_multi_grid
    from gpu4pyscf.pbc.grad import rhf as gpu_grad
except:
    pass

verbose = 6


def make_lif_cell(ke_cutoff, precision, super_cell):
    lif_cell = """
Li 0.000000 0.000000 0.000000
F 2.013150 2.013150 2.013150
Li 0.000000 2.013150 2.013150
Li 2.013150 0.000000 2.013150
Li 2.013150 2.013150 0.000000
F 2.013150 0.000000 0.000000
F 0.000000 2.013150 0.000000
F 0.000000 0.000000 2.013150
"""

    a = np.array([[4.0263, 0, 0], [0, 4.0263, 0], [0, 0, 4.0263]])
    cell = gto.M(
        a=a,
        atom=lif_cell,
        basis="gth-dzvp",
        verbose=6,
        unit="aa",
        ke_cutoff=ke_cutoff,
        precision=precision,
        pseudo="gth-pade",
    )
    cell = tools.super_cell(cell, super_cell)
    cell.build()
    return cell


def make_multi_grid_object(mf, version):
    if version == "GPU":
        mf._numint = gpu_multi_grid.MultiGridNumInt(mf.cell)
        return mf
    elif version == "CPU":
        mf._numint = cpu_multi_grid.MultiGridNumInt2(mf.cell)
        return mf

    raise ValueError(f"Unknown version: {version}")


def make_mf(cell, xc, version):
    mf = None
    if "CPU" in version:
        mf = cpu_pbcdft.RKS(cell)
    else:
        mf = gpu_pbcdft.RKS(cell)
    mf.xc = xc
    mf.init_guess = "atom"
    mf = make_multi_grid_object(mf, version)
    return mf


def make_gradient(mf, version):
    if "CPU" in version:
        return cpu_grad.Gradients(mf)
    else:
        return gpu_grad.Gradients(mf)


def print_snipping_line():
    print()
    print("-" * 30, "snip me", "-" * 30)
    print()


def print_header(name):
    print("=" * 100)
    print(name)
    print("=" * 100)


def run(ke_cutoff, precision, super_cell, xc, version):
    print_snipping_line()
    print_header(
        f"ke_cutoff={ke_cutoff}, precision={precision}, super_cell={super_cell}, xc={xc}, version={version}"
    )
    cell = make_lif_cell(ke_cutoff, precision, super_cell)
    mf = make_mf(cell, xc, version)
    mf.kernel()
    if version != "GDF_CPU":
        grad = make_gradient(mf, version)
        grad.kernel()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run DFT calculations on lif structure"
    )
    parser.add_argument(
        "platform",
        choices=["cpu", "gpu"],
        help="Choose between CPU or GPU implementation",
    )
    args = parser.parse_args()

    if args.platform == "cpu":
        versions = ["CPU"]
    else:
        versions = ["GPU"]
    for super_cell in [(2, 2, 2), (3, 3, 3), (4, 4, 4)]:
        for precision in [1e-6]:
            for ke_cutoff in [140]:
                for version in versions:
                    for xc in ["PBE"]:
                        run(ke_cutoff, precision, super_cell, xc, version)
