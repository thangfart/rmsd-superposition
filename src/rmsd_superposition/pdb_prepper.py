import numpy as np
from .rmsd_computer import RMSDComputer
from Bio.PDB.Atom import Atom
from Bio.PDB.Chain import Chain
from Bio.PDB.Residue import Residue
from Bio.PDB.PDBParser import PDBParser
from Bio.PDB import PDBIO
import copy


class PDBPrepper:
    """
    Prepare C_alpha coordinates (two arrays as end-product),
    from two models (1 and 0 by default) of the same chain (A by default) in a PDB file
    so they can be fed into RMSDComputer(A, B).
        
    Connection to RMSDComputer class
    ----------
    - The *target* model provides coordinates for A (static).
    - The *operator* model provides coordinates for B (to be moved).
    """
    def __init__(self, pdb_filename: str, chain_id: str = "A", 
                 operator_model_idx: int = 0, target_model_idx: int = 1):
        """
        Docstring for __init__
        
        :param self: Description
        :param pdb_filename: Description
        :type pdb_filename: str
        :param chain_id: Description
        :type chain_id: str
        :param operator_model_idx: Description
        :type operator_model_idx: int
        :param target_model_idx: Description
        :type target_model_idx: int
        """
        self._filename= pdb_filename
        self._chain_id = chain_id
        self._operator_model_idx = operator_model_idx
        self._target_model_idx = target_model_idx
        
        # load pdb
        parser =  PDBParser(QUIET=True)
        self._structure = parser.get_structure("my_structure", self._filename)
        
        # extract target and operating model
        self._target_model= self._structure[self._target_model_idx]
        self._operator_model = self._structure[self._operator_model_idx]
        
        # extract correct chain from each model ("A" according to exercise)
        self._target_chain = self._target_model[self._chain_id]
        self._operator_chain = self._operator_model[self._chain_id]
        
        # endproducts
        self._A = None
        self._B = None
        
        # maube useful but after calcs
        # extract C_alpha_coords from both chains
        self._C_alpha_target_dict: dict = {}
        self._C_alpha_operator_dict: dict = {}
        self._common_residue_ids = None
        self._N = None

    # --  Private helpers -- #
    @staticmethod
    def _extract_C_alphas_of_chain(chain: Chain):
        """
        Docstring for _extract_C_alphas_of_chain
        
        :param self: Description
        :param chain: Description
        :type chain: Chain
        """
        residue_i: Residue
        atom_j: Atom
        C_alpha_dict = {}
        for residue_i in chain:
            for atom_j in residue_i:
                if atom_j.get_name() == "CA":
                    C_alpha_dict[residue_i.get_id()] = atom_j.get_coord()
                    break
        return C_alpha_dict
                    
    @staticmethod
    def _match_common_residues_of_2_chains(C_alpha_target: dict, C_alpha_operator: dict):
        """
        Docstring for _match_common_residues
        
        :param C_alpha_target: Dictionary of residue id, C_a coords of Target (model 1)
        :type C_alpha_target: dict of key,value = residue id, C_a coords 
        :param C_alpha_operator: Dictionary of residue id, C_a coords of Operator (model 0)
        :type C_alpha_operator: dict of key,value = residue id, C_a coords 
        """
        C_alpha_target_ids = set(C_alpha_target.keys())
        C_alpha_operator_ids = set(C_alpha_operator.keys())
        return sorted(C_alpha_target_ids & C_alpha_operator_ids) #common residues list 

    # -- Public pipeline/the machine -- #
    def prep_coords(self):
        """
        Prepare coordinate matrices A and B for RMSD computation.

        This method:
        - Extracts C-alpha coordinates from the target and operator chains
        - Identifies common residue IDs between both chains
        - Builds coordinate matrices A (target) and B (operator) with shape (3, N)

        This method must be called before get_prepped_coords().
        """
        # extraction of C_alpha
        self._C_alpha_target_dict = self._extract_C_alphas_of_chain(self._target_chain)
        self._C_alpha_operator_dict = self._extract_C_alphas_of_chain(self._operator_chain)
        
        # match residues ids
        self._common_residue_ids = self._match_common_residues_of_2_chains(self._C_alpha_target_dict, self._C_alpha_operator_dict)
        self._N = len(self._common_residue_ids)
        
        #build the matrices
        self._A = np.array([self._C_alpha_target_dict[residue_id] for residue_id in self._common_residue_ids]).T
        self._B = np.array([self._C_alpha_operator_dict[residue_id] for residue_id in self._common_residue_ids]).T
        
    
    # -- Public Getters -- #
    def get_prepped_coords(self):
        """
        Return the prepared coordinate matrices A and B.

        Returns
        -------
        A : np.ndarray, shape (3, N)
            Target coordinates
        B : np.ndarray, shape (3, N)
            Operator coordinates

        Raises
        ------
        RuntimeError
            If prep_coords() has not been called yet.
        """
        if self._A is None or self._B is None:
            raise RuntimeError("Coordinates of A and B have not been prepared yet. Call prep_coords() first.")
        return self._A, self._B
    
    def apply_trf_to_operator_model(self, 
                                     R:np.ndarray, 
                                     t:np.ndarray):
        """
        Apply a rigid-body transformation to the operator model.

        The transformation is defined by a rotation matrix R and
        a translation vector t, and is applied to all atoms in the
        operator model. The target model is left unchanged.

        Parameters
        ----------
        R : np.ndarray, shape (3, 3)
            Rotation matrix obtained from RMSDComputer
        t : np.ndarray, shape (3,)
            Translation vector obtained from RMSDComputer

        Returns
        -------
        structure_copy : Bio.PDB.Structure.Structure
            Deep-copied structure with the transformed operator model
        """
        structure_copy = copy.deepcopy(self._structure)
        operator_model = structure_copy[self._operator_model_idx]
        
        for chain in operator_model:
            for residue in chain:
                for atom in residue:
                    org_coord = atom.get_coord()
                    transformed_coord = R @ org_coord + t
                    atom.set_coord(transformed_coord)
                    
        return structure_copy

    def write_superposed_pdb(self, rmsd_computer:RMSDComputer, out_filename: str):
        """
        Write a PDB file containing the superposed operator model.

        This method applies the rotation and translation computed by
        RMSDComputer to the operator model and writes the transformed
        structure to a PDB file.

        Parameters
        ----------
        rmsd_computer : RMSDComputer
            RMSDComputer instance with computed rotation matrix and translation vector
        out_filename : str
            Path to the output PDB file
        """
        #get rotation matrix and translation vector from RMSD object
        R = rmsd_computer.R
        t = rmsd_computer.translation
        
        # apply to all atoms by callling trf method
        structure_transformed_operator = self.apply_trf_to_operator_model(R, t)
        
        pdb_io_writer = PDBIO()
        pdb_io_writer.set_structure(structure_transformed_operator)
        pdb_io_writer.save(out_filename)
    
        
    
        
        
        
    
    
        
        