"""
Download proteins with biological annotations for validation.

Uses curated protein datasets with:
- Pfam family annotations
- GO (Gene Ontology) terms
- EC (Enzyme Commission) numbers
- Swiss-Prot quality annotations
"""

import requests
import json
from pathlib import Path
import time
from collections import defaultdict


def download_pfam_families():
    """
    Download representative proteins from major Pfam families.

    Returns proteins from well-characterized families like:
    - Protein kinases (PF00069)
    - Serine proteases (PF00089)
    - Immunoglobulin domain (PF00047)
    - DNA-binding domains
    """
    print("Downloading Pfam family representatives...")

    # Major protein families (Pfam ID → description)
    families = {
        'PF00069': 'Protein kinase domain',
        'PF00089': 'Trypsin (serine protease)',
        'PF00096': 'Zinc finger C2H2 type',
        'PF00104': 'Ligand-binding domain of nuclear receptor',
        'PF00106': 'Short-chain dehydrogenase',
        'PF00169': 'PH domain (pleckstrin homology)',
        'PF00400': 'WD40 repeat',
        'PF07714': 'Protein tyrosine kinase',
        'PF00067': 'Cytochrome P450',
        'PF00001': '7 transmembrane receptor (rhodopsin family)'
    }

    proteins_by_family = defaultdict(list)

    for pfam_id, description in families.items():
        print(f"  Fetching {pfam_id}: {description}")

        # Query UniProt for proteins with this Pfam domain
        url = "https://rest.uniprot.org/uniprotkb/search"
        params = {
            'query': f'(xref:pfam-{pfam_id}) AND (reviewed:true)',  # Swiss-Prot only
            'format': 'json',
            'size': 100  # Get 100 proteins per family
        }

        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            for entry in data.get('results', []):
                protein_info = {
                    'uniprot_id': entry['primaryAccession'],
                    'name': entry.get('proteinDescription', {}).get('recommendedName', {}).get('fullName', {}).get('value', 'Unknown'),
                    'sequence': entry['sequence']['value'],
                    'length': entry['sequence']['length'],
                    'organism': entry.get('organism', {}).get('scientificName', 'Unknown'),
                    'pfam_family': pfam_id,
                    'pfam_description': description
                }
                proteins_by_family[pfam_id].append(protein_info)

            print(f"    Found {len(proteins_by_family[pfam_id])} proteins")
            time.sleep(0.5)  # Rate limiting

        except Exception as e:
            print(f"    Error fetching {pfam_id}: {e}")
            continue

    return proteins_by_family, families


def download_enzyme_classes():
    """
    Download proteins from different enzyme classes (EC numbers).

    EC classes:
    - EC 1.x.x.x: Oxidoreductases
    - EC 2.x.x.x: Transferases
    - EC 3.x.x.x: Hydrolases
    - EC 4.x.x.x: Lyases
    - EC 5.x.x.x: Isomerases
    - EC 6.x.x.x: Ligases
    """
    print("\nDownloading enzymes by EC classification...")

    ec_classes = {
        '1': 'Oxidoreductases',
        '2': 'Transferases',
        '3': 'Hydrolases',
        '4': 'Lyases',
        '5': 'Isomerases',
        '6': 'Ligases'
    }

    enzymes_by_class = defaultdict(list)

    for ec_main, description in ec_classes.items():
        print(f"  Fetching EC {ec_main}.x.x.x: {description}")

        url = "https://rest.uniprot.org/uniprotkb/search"
        params = {
            'query': f'(ec:{ec_main}.*) AND (reviewed:true)',
            'format': 'json',
            'size': 50  # 50 per EC class
        }

        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            for entry in data.get('results', []):
                # Extract EC numbers
                ec_numbers = []
                for xref in entry.get('uniProtKBCrossReferences', []):
                    if xref.get('database') == 'EC':
                        ec_numbers.append(xref.get('id'))

                protein_info = {
                    'uniprot_id': entry['primaryAccession'],
                    'name': entry.get('proteinDescription', {}).get('recommendedName', {}).get('fullName', {}).get('value', 'Unknown'),
                    'sequence': entry['sequence']['value'],
                    'length': entry['sequence']['length'],
                    'organism': entry.get('organism', {}).get('scientificName', 'Unknown'),
                    'ec_class': ec_main,
                    'ec_numbers': ec_numbers,
                    'ec_description': description
                }
                enzymes_by_class[ec_main].append(protein_info)

            print(f"    Found {len(enzymes_by_class[ec_main])} enzymes")
            time.sleep(0.5)

        except Exception as e:
            print(f"    Error fetching EC {ec_main}: {e}")
            continue

    return enzymes_by_class, ec_classes


def download_homolog_pairs():
    """
    Download known homologous protein pairs.

    Focus on highly conserved proteins with orthologs across species:
    - Hemoglobin (across vertebrates)
    - Insulin (across mammals)
    - Cytochrome c (across eukaryotes)
    """
    print("\nDownloading homologous protein families...")

    homolog_families = {
        'hemoglobin': {
            'description': 'Hemoglobin subunit alpha',
            'species': ['Homo sapiens', 'Mus musculus', 'Rattus norvegicus', 'Gallus gallus', 'Danio rerio']
        },
        'insulin': {
            'description': 'Insulin',
            'species': ['Homo sapiens', 'Mus musculus', 'Rattus norvegicus', 'Sus scrofa', 'Bos taurus']
        },
        'cytochrome_c': {
            'description': 'Cytochrome c',
            'species': ['Homo sapiens', 'Saccharomyces cerevisiae', 'Arabidopsis thaliana', 'Drosophila melanogaster']
        }
    }

    homologs = defaultdict(list)

    for family_key, family_data in homolog_families.items():
        print(f"  Fetching {family_key}: {family_data['description']}")

        for species in family_data['species']:
            url = "https://rest.uniprot.org/uniprotkb/search"
            params = {
                'query': f'(protein_name:{family_data["description"]}) AND (organism_name:"{species}") AND (reviewed:true)',
                'format': 'json',
                'size': 5
            }

            try:
                response = requests.get(url, params=params, timeout=30)
                response.raise_for_status()
                data = response.json()

                for entry in data.get('results', []):
                    protein_info = {
                        'uniprot_id': entry['primaryAccession'],
                        'name': entry.get('proteinDescription', {}).get('recommendedName', {}).get('fullName', {}).get('value', 'Unknown'),
                        'sequence': entry['sequence']['value'],
                        'length': entry['sequence']['length'],
                        'organism': entry.get('organism', {}).get('scientificName', 'Unknown'),
                        'family': family_key,
                        'family_description': family_data['description']
                    }
                    homologs[family_key].append(protein_info)

                time.sleep(0.5)

            except Exception as e:
                print(f"    Error fetching {species}: {e}")
                continue

        print(f"    Found {len(homologs[family_key])} homologs")

    return homologs, homolog_families


def create_biological_test_mapping(proteins_by_family, enzymes_by_class, homologs):
    """
    Create mapping from protein sequences to biological annotations.

    Returns:
        sequence_to_annotation: Dict mapping sequence → annotation data
        test_pairs: List of positive/negative protein pairs
    """
    sequence_to_annotation = {}
    all_sequences = []

    # Add Pfam families
    for pfam_id, proteins in proteins_by_family.items():
        for protein in proteins:
            seq = protein['sequence']
            sequence_to_annotation[seq] = {
                'uniprot_id': protein['uniprot_id'],
                'name': protein['name'],
                'organism': protein['organism'],
                'pfam_family': pfam_id,
                'pfam_description': protein['pfam_description'],
                'type': 'pfam'
            }
            all_sequences.append(seq)

    # Add enzyme classes
    for ec_class, enzymes in enzymes_by_class.items():
        for enzyme in enzymes:
            seq = enzyme['sequence']
            if seq not in sequence_to_annotation:
                sequence_to_annotation[seq] = {
                    'uniprot_id': enzyme['uniprot_id'],
                    'name': enzyme['name'],
                    'organism': enzyme['organism'],
                    'ec_class': ec_class,
                    'ec_numbers': enzyme['ec_numbers'],
                    'ec_description': enzyme['ec_description'],
                    'type': 'enzyme'
                }
                all_sequences.append(seq)

    # Add homolog families
    for family_key, proteins in homologs.items():
        for protein in proteins:
            seq = protein['sequence']
            if seq not in sequence_to_annotation:
                sequence_to_annotation[seq] = {
                    'uniprot_id': protein['uniprot_id'],
                    'name': protein['name'],
                    'organism': protein['organism'],
                    'homolog_family': family_key,
                    'family_description': protein['family_description'],
                    'type': 'homolog'
                }
                all_sequences.append(seq)

    print(f"\nCreated annotation mapping:")
    print(f"  Total annotated sequences: {len(sequence_to_annotation)}")
    print(f"  Pfam families: {len(proteins_by_family)}")
    print(f"  Enzyme classes: {len(enzymes_by_class)}")
    print(f"  Homolog families: {len(homologs)}")

    return sequence_to_annotation, all_sequences


def main():
    print("="*80)
    print("DOWNLOADING ANNOTATED PROTEINS FOR BIOLOGICAL VALIDATION")
    print("="*80)

    project_root = Path(__file__).parent.parent
    data_dir = project_root / 'data' / 'biological_validation'
    data_dir.mkdir(parents=True, exist_ok=True)

    # Download protein families
    proteins_by_family, pfam_descriptions = download_pfam_families()

    # Download enzyme classes
    enzymes_by_class, ec_descriptions = download_enzyme_classes()

    # Download homolog pairs
    homologs, homolog_descriptions = download_homolog_pairs()

    # Create mapping
    sequence_to_annotation, all_sequences = create_biological_test_mapping(
        proteins_by_family, enzymes_by_class, homologs
    )

    # Save results
    print(f"\nSaving data...")

    # Save sequences
    sequences_file = data_dir / 'annotated_sequences.txt'
    with open(sequences_file, 'w') as f:
        for seq in all_sequences:
            f.write(seq + '\n')
    print(f"  Saved {len(all_sequences)} sequences to {sequences_file}")

    # Save annotations
    annotations_file = data_dir / 'annotations.json'
    with open(annotations_file, 'w') as f:
        json.dump(sequence_to_annotation, f, indent=2)
    print(f"  Saved annotations to {annotations_file}")

    # Save protein families
    families_file = data_dir / 'protein_families.json'
    families_data = {
        'pfam': {pfam_id: {'description': desc, 'proteins': proteins}
                for pfam_id, (desc, proteins) in zip(pfam_descriptions.keys(),
                                                      zip(pfam_descriptions.values(), proteins_by_family.values()))},
        'enzymes': {ec: {'description': desc, 'proteins': enzymes}
                   for ec, (desc, enzymes) in zip(ec_descriptions.keys(),
                                                  zip(ec_descriptions.values(), enzymes_by_class.values()))},
        'homologs': {family: {'description': desc['description'], 'proteins': proteins}
                    for family, (desc, proteins) in zip(homolog_descriptions.keys(),
                                                        zip(homolog_descriptions.values(), homologs.values()))}
    }

    with open(families_file, 'w') as f:
        json.dump(families_data, f, indent=2)
    print(f"  Saved family data to {families_file}")

    print("\n" + "="*80)
    print("✅ DOWNLOAD COMPLETE!")
    print("="*80)
    print(f"\nNext steps:")
    print(f"1. Generate ESM-2 embeddings for these sequences")
    print(f"2. Run biological validation tests")
    print(f"3. Compare quantized vs full precision on biological tasks")


if __name__ == "__main__":
    main()
