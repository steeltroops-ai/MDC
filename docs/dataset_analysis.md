# Dataset Analysis: Make Data Count Competition

**Last Updated**: 2025-01-29  
**Analysis Status**: Complete  
**Data Version**: Competition Dataset v1.0

## Training Data Analysis

### File Structure Analysis

```
Total Files: 981
├── train_labels.csv (1,068 entries)
├── sample_submission.csv (14 entries)
├── train/ (PDF + XML articles)
└── test/ (PDF + XML articles, ~2,600 articles)
```

### Training Labels Distribution (`train_labels.csv`)

#### Class Distribution Analysis

```python
# Analyzed from train_labels.csv (1,066 total entries)
Primary:    270 entries (25.3%)
Secondary:  449 entries (42.1%)
Missing:    347 entries (32.6%)
```

**Critical Finding**:

- **Significant class imbalance**: Secondary citations dominate (42.1%)
- **Large missing data**: 32.6% of entries marked as "Missing"
- **Primary citations underrepresented**: Only 25.3% of total

#### Dataset Identifier Patterns

##### DOI Patterns (https://doi.org/)

```
Top Repository Prefixes (from 668 DOI entries):
- 10.6084/*           # 223 entries - European Nucleotide Archive
- 10.5061/dryad.*     # 82 entries - Dryad Digital Repository
- 10.5517/ccdc.csd.*  # 75 entries - Cambridge Crystallographic Data Centre
- 10.15468/*          # 46 entries - GBIF (Global Biodiversity Information)
- 10.5066/*           # 36 entries - USGS Data Repository
```

##### Accession ID Patterns

```
Repository Types:
- GSE[0-9]+          # Gene Expression Omnibus
- PDB [A-Z0-9]+      # Protein Data Bank
- E-[A-Z]+-[0-9]+    # ArrayExpress
- CHEMBL[0-9]+       # ChEMBL Database
- PRJE[0-9]+         # NCBI BioProject
```

### Article Identifier Analysis

#### Article DOI Format

- **Pattern**: `10.1002_*` (Wiley publications predominantly)
- **Normalization**: Underscores replace forward slashes
- **Full Format**: `https://doi.org/10.1002/[suffix]`

#### Article Statistics

- **Unique Articles**: 523 articles in training set
- **Average Citations per Article**: 2.0 dataset references
- **Citation Distribution**: Ranges from 1-10+ citations per article

#### Coverage Statistics

- **XML Availability**: ~75% of PDF articles have XML counterparts
- **Processing Strategy**: XML preferred for structured extraction, PDF fallback

## Sample Submission Analysis

### Format Validation

```csv
row_id,article_id,dataset_id,type
0,10.1002_cssc.202201821,https://doi.org/10.5281/zenodo.7074790,Primary
1,10.1002_esp.5090,CHEMBL1097,Secondary
```

#### Key Observations

1. **Row Indexing**: Sequential integers starting from 0
2. **Article Format**: DOI without https://doi.org/ prefix, underscores for slashes
3. **Dataset Format**: Full DOI format OR accession ID
4. **Type Values**: Exactly "Primary" or "Secondary" (case-sensitive)

### Class Distribution Comparison

#### Sample Submission (14 entries)

- **Primary**: 12/14 entries (85.7%)
- **Secondary**: 2/14 entries (14.3%)

#### Training Data (1,066 entries, excluding Missing)

- **Primary**: 270/719 entries (37.6%)
- **Secondary**: 449/719 entries (62.4%)

**Critical Discrepancy**: Sample submission shows Primary dominance while training data shows Secondary dominance. This suggests potential data distribution shift between train/test sets.

## Data Quality Assessment

### Completeness Analysis

#### Missing Data Issues

1. **XML Coverage**: 25% of articles lack XML format
2. **Label Completeness**: Significant "Missing" entries in training
3. **Identifier Consistency**: Mixed DOI formats in source text

#### Data Integrity Checks

- [ ] **DOI Validation**: All DOIs resolve to valid resources
- [ ] **Accession ID Validation**: Repository-specific format compliance
- [ ] **Article Accessibility**: All training articles available
- [ ] **Label Consistency**: No conflicting annotations

### Text Extraction Challenges

#### PDF Processing Issues

1. **OCR Quality**: Scanned documents may have extraction errors
2. **Layout Complexity**: Multi-column scientific papers
3. **Special Characters**: Mathematical symbols and Unicode
4. **Reference Formatting**: Inconsistent citation styles

#### XML Processing Advantages

1. **Structured Content**: Clear section demarcation
2. **Metadata Access**: Author, title, abstract extraction
3. **Reference Lists**: Formal citation parsing
4. **Text Quality**: Clean, searchable content

## Statistical Patterns

### Citation Context Analysis

#### Primary Citation Indicators

- **Language Patterns**: "data available at", "deposited in", "accessible from"
- **Section Locations**: Methods, Data Availability, Supplementary
- **Proximity Markers**: Near author affiliations, funding statements

#### Secondary Citation Indicators

- **Language Patterns**: "obtained from", "downloaded from", "previously published"
- **Section Locations**: Introduction, Methods, Related Work
- **Reference Context**: Formal bibliography citations

### Repository Distribution

#### Most Common Repositories (Estimated)

1. **Dryad Digital Repository**: Ecological and evolutionary data
2. **Zenodo**: General-purpose research data
3. **CCDC**: Crystallographic data
4. **NCBI Databases**: Biological sequences and experiments
5. **Institutional Repositories**: University-specific collections

## Processing Strategy Recommendations

### Multi-Modal Extraction Pipeline

```
1. XML Processing (Primary)
   ├── Structured section extraction
   ├── Reference list parsing
   └── Metadata extraction

2. PDF Processing (Fallback)
   ├── Text extraction (PyMuPDF/PDFMiner)
   ├── Layout analysis
   └── OCR correction

3. Hybrid Validation
   ├── Cross-format consistency checks
   ├── Identifier normalization
   └── Context validation
```

### Feature Engineering Targets

#### Text-Based Features

- **TF-IDF Vectors**: Document and section-level
- **N-gram Patterns**: Citation context phrases
- **Position Features**: Section location, paragraph position
- **Linguistic Features**: POS tags, dependency parsing

#### Identifier-Based Features

- **Repository Classification**: Domain-specific patterns
- **Format Validation**: DOI vs Accession ID detection
- **Proximity Scoring**: Distance from identifier mentions
- **Co-occurrence Patterns**: Multiple identifiers per article

## Validation Strategy

### Cross-Validation Approach

- **Article-Level Grouping**: Prevent data leakage
- **Stratified Sampling**: Maintain class distribution
- **Temporal Considerations**: Publication date awareness
- **Repository Balancing**: Ensure diverse data sources

### Performance Monitoring

- **Per-Repository Metrics**: Repository-specific F1 scores
- **Citation Type Analysis**: Primary vs Secondary performance
- **Error Pattern Analysis**: Common misclassification causes
- **Confidence Calibration**: Prediction uncertainty quantification

## Data Preprocessing Requirements

### Text Normalization

1. **Unicode Handling**: Proper encoding for special characters
2. **DOI Standardization**: Convert all formats to https://doi.org/ prefix
3. **Whitespace Cleanup**: Remove extra spaces and line breaks
4. **Section Identification**: Extract relevant content sections

### Identifier Extraction

1. **Regex Patterns**: Repository-specific extraction rules
2. **Context Windows**: Surrounding text for classification
3. **Validation Rules**: Format compliance checking
4. **Deduplication**: Handle multiple mentions of same identifier

---

**Related Documents**: [Competition Reference](competition_reference.md) | [Implementation Log](implementation_log.md)
