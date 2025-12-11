from .rmsd_computer import RMSDComputer # Import the class from the other file
from .pdb_prepper import PDBPrepper
from Bio.PDB import PDBList
from pathlib import Path
 
A = [[ 18.92238689,  9.18841188,  8.70764463,  9.38130981,  8.53057997],
              [ 1.12391951,  0.8707568 ,  1.01214183,  0.59383894,  0.65155349],
              [ 0.46106398,  0.62858099, -0.02625641,  0.35264203,  0.53670857]]

B = [[ 1.68739355,  1.38774297,  2.1959675 ,  1.51248281,  1.70793414],
              [ 8.99726755,  8.73213223,  8.86804272,  8.31722197,  8.9924607 ],
              [ 1.1668153 ,  1.1135669 ,  1.02279055,  1.06534992,  0.54881902]]

pdb_protein_path = "../data/1LCD.pdb"
PDB_ID_0 = "1LCD"
THIS_FILE = Path(__file__).resolve()
PACKAGE_DIR = THIS_FILE.parent              # src/rmsd_superposition
SRC_DIR = PACKAGE_DIR.parent                # src
ROOT_PATH = SRC_DIR.parent                  # repo root
DATA_FOLDER_PATH = ROOT_PATH / "data" 

FILE_FORMAT_0 = "pdb"


def part1(a=A,b=B)->None:
    # --- Test Data ---

    # --- Execution ---
    rmsd_computer = RMSDComputer(a, b)
    rmsd_computer.run()

   # --- "checks"--
    #print("Test coordinates")
    #print("Rotation: \n", rmsd_computer.R) 
    print(f"RMSD coord & svd form (test a and test b): \n {rmsd_computer.rmsd_val_coordinate_based:.3f}", 
          f"{rmsd_computer.rmsd_val_svd_closed_form:.3f}")

def part2()->None:
    prep = PDBPrepper(pdb_protein_path)           # or full path if fail
    prep.prep_coords()
    A, B = prep.get_prepped_coords()

    rmsd_computer = RMSDComputer(A, B)
    rmsd_computer.run()
    print(f"RMSD_coord\n""RMSD_svd:"
          f"Coordinate-based: {rmsd_computer.rmsd_val_coordinate_based:.3f}\n"
          f"SVD-based: {rmsd_computer.rmsd_val_svd_closed_form:.3f}")


def visualize_superposed(
    pdb_id: str = PDB_ID_0,
    chain_id: str = "A",
    operator_model_idx: int = 0,
    target_model_idx: int = 1,
    out_pdb_filename: str | None = None,
    ) -> None:   
    
    DATA_FOLDER_PATH.mkdir(exist_ok=True)
    pdbl = PDBList()
    pdb_file_path = pdbl.retrieve_pdb_file(
        pdb_code=pdb_id,
        pdir=str(DATA_FOLDER_PATH),
        file_format=FILE_FORMAT_0
    )
    
    prepper = PDBPrepper(pdb_filename=pdb_file_path, 
                         chain_id=chain_id, 
                         operator_model_idx=operator_model_idx, 
                         target_model_idx=target_model_idx)
    prepper.prep_coords()
    A, B = prepper.get_prepped_coords()
    
    rmsd_computer = RMSDComputer(A, B)
    rmsd_computer.run()
    print(
        f"RMSD_coord, RMSD_svd for {pdb_id}, chain {chain_id}, models {operator_model_idx}->{target_model_idx}: "
        f"{rmsd_computer.rmsd_val_coordinate_based:.3f}, {rmsd_computer.rmsd_val_svd_closed_form:.3f}"
    )
    
    if out_pdb_filename is None:
        out_pdb_filename = (
            f"{pdb_id}_chain{chain_id}_M{operator_model_idx}_{target_model_idx}_aligned."
            f"{FILE_FORMAT_0}"
        )
    
    out_fname_path = DATA_FOLDER_PATH / out_pdb_filename
    prepper.write_superposed_pdb(rmsd_computer, str(out_fname_path))
    print(f"Aligned structure copy written to: {out_fname_path}")
    
if __name__ == "__main__":
   visualize_superposed(out_pdb_filename="test3_1lcd.pdb")
