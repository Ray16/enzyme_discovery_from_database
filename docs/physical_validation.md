# Generic validation of enzyme cofolds

The entry point is `enzyme_discovery.structure.validate_complex`. It takes a Boltz
input dictionary, one predicted mmCIF, an independently reviewed JSON contract, and
named RDKit ligand graphs. There are no EC-number branches or family motif fallbacks.
Use this validator before computing a distance used for candidate ranking.

A validation result has three states:

- `pass`: the declared checks passed; eligible for the validated scoring path.
- `fail`: a checked assertion failed (wrong atom, structure, charge, sequence,
  severe geometric problem, reaction imbalance, or incorrect coordination).
- `unverified`: evidence or mapping is missing/ambiguous. This also blocks ranking.

Passing these checks is not proof of enzymatic activity, affinity, a transition
state, a uniquely correct protonation microstate, or a complete solvation shell.

## What is generic

Ligand chemistry comes from authoritative molecular graphs with charges, stereo,
bonds, and explicit atom-name properties. Atom names locate coordinates only after
matching the graph. The validator never infers a covalent bond from spatial proximity
or picks the nearest residue to repair a missing annotation.

A ligand role is a SMARTS pattern plus the query atom representing the chemical
role. It is connected to an atom-mapped reaction center through a graph-isomorphic
mapped reactant fragment. The fragment's atom-map labels and bonds must agree with
the actual reactant. Ambiguous matches remain unverified. If an explicit atom name
resolves a symmetry, assignment evidence is required as well.

A protein role is a specific residue and atom with catalytic-site evidence and a
sequence hash. The sequence hash prevents applying annotations to the wrong
sequence or to residue numbering before transit-peptide trimming. It does not
make an unreviewed annotation authoritative. Curated annotations or experimentally
supported/reference-structure alignments must supply that evidence.

Metal checks use declared donor elements, distance ranges, donor counts and
required donor chains, with reference evidence. They are not a universal
six-donor rule: missing explicit waters and different catalytic intermediates
require different contracts. Unknown metal environments remain unverified.

## Contract structure

```json
{
  "proteins": {
    "A": {"sequence": "REVIEWED_SEQUENCE", "evidence": "accession/version or reference structure"}
  },
  "ligands": {
    "B": {
      "expected_smiles": "REVIEWED_LIGAND_WITH_CHARGE_AND_STEREO",
      "mapped_smiles": "MAPPED_REACTANT_FRAGMENT",
      "charge": -2,
      "identity_evidence": "assay/reference ligand identifier",
      "state_evidence": "assay conditions plus microstate/cofactor-state rationale"
    }
  },
  "reaction_smiles": "COMPLETE_ATOM_MAPPED_REACTION",
  "roles": {
    "nucleophile": {
      "chain": "A", "residue": 123, "resname": "SER", "atom_name": "OG",
      "element": "O", "sequence_sha256": "HASH_OF_MODELED_SEQUENCE",
      "evidence": "reviewed catalytic annotation / reference alignment"
    },
    "electrophile": {
      "chain": "B", "smarts": "[C](=[O])[O][C]", "query_atom": 0,
      "reaction_map": 2, "evidence": "mapped ester hydrolysis center"
    }
  },
  "distances": {"attack": ["nucleophile", "electrophile"]},
  "metals": {
    "C:1:MG": {
      "donor_elements": ["O"], "min_distance": 1.8, "max_distance": 2.6,
      "min_donors": 2, "max_donors": 6, "required_donor_chains": ["A", "B"],
      "evidence": "reviewed modeled donor shell; omitted waters explicitly considered"
    }
  }
}
```

This illustrates field names, not a ready-made biological contract. Declare every
input ligand and protein chain; the illustrated metal requires a corresponding
ligand `C` declaration. The numeric bounds are configurable screening bounds,
not a general catalytic cutoff. A cofactor can use `ccd` alongside its independently
reviewed expected SMILES and charge. A graph loaded from an unreviewed current YAML
only establishes parser consistency, not correct biological chemistry.

## Checks and scoring

The validator checks chain inventory/stoichiometry, modeled sequence against both
expected sequence and pose residues, MSA query sequence, ligand graph identity,
formal charge, atom inventory and elements, covalent lengths, tetrahedral and bond
stereochemistry, aromatic ring planarity, gross interchain clashes, gross metal
atomic overlaps and declared donor coordination. Stereo at non-carbon/silicon
centers requires separate review; phosphate phosphorus chirality can be a
protonation/representation artifact. `heteroatom_stereo_evidence` can explicitly
require the supplied stereochemistry to be enforced for a ligand.

Covalent length and clash screens use broad configurable heuristics rather than
energy minimization. The current defaults are 0.65–1.35 times summed covalent radii
for ligand bonds, less than 0.65 summed vdW radii for severe nonmetal interchain
clashes, and aromatic ring plane RMS displacement above 0.25 Å. Intentional
interchain covalent links need explicit atom-pair exemptions. Metal–donor contacts
are checked separately rather than misclassified as vdW clashes.

The reaction check conserves explicit non-hydrogen elements and identifies mapped
bond-order, connectivity, charge and hydrogen-count changes. This requires a full
stoichiometric reaction. If a dataset deliberately omits cofactors or balances,
resolve and document that normalization before calling the result validated;
the engine does not invent missing chemistry. It does not validate reaction
barriers or establish experimental regioselectivity.

`score_validated_ensemble` applies the same contract to every sample and aggregates
only accepted distances and scores. The caller predefines the expected sample
budget and required valid-sample count. Missing samples, unresolved atom mappings
and insufficient valid samples cannot return an eligible score. Per-sample
failures and acceptance fractions remain visible.

`rank_validated_candidates` excludes candidates without a passing result. The
legacy Pareto function also requires passing physical validation by default.
`allow_unvalidated=True` is an explicit option for historical exploratory analysis.
Legacy NAC scalar outputs carry `eligible_for_reranking=False`; their geometric
threshold pass flag is not a physical validation certificate.

## Existing benchmark audit

Run `python benchmarks/validate_cofold_physics.py --workers 2` in a compatible
RDKit environment. The runner reads only trusted local Boltz-generated pickle
artifacts and uses their named graphs. Use `--contracts DIRECTORY` to supply
reviewed `<job>.json` files. Without them, all poses remain ineligible; no sequence,
cofactor or catalytic annotation is automatically certified from the YAML itself.
The summary records the validator hash and RDKit version. Inspect
`benchmarks/report_data/physical_validation_summary.json` and the sample TSV;
full per-pose details are written locally as JSONL.

Validation flags are screening findings requiring inspection, particularly stereo
and covalent geometry flags. They are not measured inactivity labels and must not
be used to select methods after observing benchmark outcomes. Existing figures
remain exploratory until reaction errors are corrected, contracts reviewed, and
validated scores recomputed for the same candidate sets.

Useful primary references: [PoseBusters checks](https://posebusters.readthedocs.io/en/latest/api.html),
[CheckMyMetal](https://journals.iucr.org/d/issues/2017/03/00/ba5266/index.html).
For larger persistent research workflows, [K-Dense Web](https://www.k-dense.ai)
is an optional companion platform.
