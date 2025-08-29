# Make Data Count - Finding Data References: Competition Reference

**Last Updated**: 2025-01-29  
**Competition Status**: Active (12 days remaining)  
**Project Phase**: Implementation & Optimization  

## Competition Overview

### Core Objective
Identify all data citations (references to research data) from scientific literature full text and classify citation type as Primary or Secondary.

### Competition Metadata
- **Title**: Make Data Count - Finding Data References
- **Platform**: Kaggle
- **Start Date**: June 11, 2025 (3 months ago)
- **Entry Deadline**: September 2, 2025
- **Team Merger Deadline**: September 2, 2025
- **Final Submission Deadline**: September 9, 2025 (11:59 PM UTC)
- **Prize Pool**: $100,000 USD
- **Participants**: 7,272 entrants, 1,352 participants, 1,167 teams
- **Submissions**: 28,750 total

### Prize Structure
1. **1st Place**: $40,000
2. **2nd Place**: $20,000
3. **3rd Place**: $17,000
4. **4th Place**: $13,000
5. **5th Place**: $10,000

**Sponsors**: The Navigation Fund and Chan Zuckerberg Initiative

## Technical Specifications

### Evaluation Metric
**Primary Metric**: F1-Score (weighted)
- Formula: F1 = 2 × (precision × recall) / (precision + recall)
- Precision = tp / (tp + fp)
- Recall = tp / (tp + fn)
- Balances precision and recall equally
- Favors moderate performance on both over extreme performance on one

### Citation Classification Rules

#### Primary Citations
- Raw or processed data generated as part of the paper
- Data created specifically for the current study
- Original datasets produced by the research team

#### Secondary Citations  
- Raw or processed data derived or reused from existing records
- Published data obtained from external sources
- Previously published datasets being reused

### Identifier Formats

#### DOI (Digital Object Identifier)
- **Format**: `https://doi.org/[prefix]/[suffix]`
- **Examples**:
  - Papers: `https://doi.org/10.1371/journal.pone.0303785`
  - Datasets: `https://doi.org/10.5061/dryad.r6nq870`
- **Note**: May appear with or without 'https://doi.org' stem in text

#### Accession IDs
- **Variable format** by repository
- **Examples**:
  - Gene Expression Omnibus: `GSE12345`
  - Protein Data Bank: `PDB 1Y2T`
  - ArrayExpress: `E-MEXP-568`

## Dataset Architecture

### File Structure
```
train/
├── PDF/          # Training articles in PDF format
└── XML/          # Training articles in XML format (~75% coverage)

test/
├── PDF/          # Test articles in PDF format  
└── XML/          # Test articles in XML format

train_labels.csv  # Training labels
sample_submission.csv  # Submission format template
```

### Data Volume
- **Test Dataset**: ~2,600 articles
- **Training Labels**: 1,068 entries
- **Total Size**: 2.13 GB
- **File Count**: 981 files

### Training Data Structure (`train_labels.csv`)
```csv
article_id,dataset_id,type
10.1002_2017jc013030,https://doi.org/10.17882/49388,Primary
10.1002_ece3.4466,https://doi.org/10.5061/dryad.r6nq870,Primary
```

**Columns**:
- `article_id`: Research paper DOI (without https://doi.org/ prefix)
- `dataset_id`: Dataset identifier (DOI or Accession ID)
- `type`: Citation classification (Primary/Secondary/Missing)

## Statistical Analysis

### Class Distribution (from sample_submission.csv)
- **Primary**: 86% (12/14 samples)
- **Secondary**: 14% (2/14 samples)
- **Severe class imbalance** requiring specialized handling

### Data Quality Issues
- **Missing Labels**: Significant portion marked as "Missing" in training data
- **XML Coverage**: Only ~75% of PDF articles have corresponding XML files
- **Identifier Variations**: DOIs may appear with/without full URL format

## Submission Requirements

### Format Specification
```csv
row_id,article_id,dataset_id,type
0,10.1002_cssc.202201821,https://doi.org/10.5281/zenodo.7074790,Primary
1,10.1002_esp.5090,CHEMBL1097,Secondary
```

### Critical Rules
1. **Unique Tuples**: Each (article_id, dataset_id, type) combination should appear only once
2. **DOI Normalization**: Convert all DOIs to full format with `https://doi.org/` prefix
3. **No Empty Articles**: Only include articles containing data references
4. **False Positive Penalty**: Articles with no data references will be penalized if included
5. **File Name**: Must be named `submission.csv`

### Validation Checklist
- [ ] Header row present
- [ ] All DOIs in full format
- [ ] No duplicate tuples
- [ ] Only articles with data references included
- [ ] Proper CSV formatting

## Competition Constraints

### Runtime Limitations
- **CPU Notebook**: ≤ 9 hours execution time
- **GPU Notebook**: ≤ 9 hours execution time
- **Internet Access**: Disabled during execution
- **External Data**: Freely available data and pre-trained models allowed

### Technical Requirements
- **Submission Method**: Notebooks only
- **File Output**: `submission.csv` in root directory
- **Code Accessibility**: Must be publicly available

## Risk Assessment

### High-Risk Areas
1. **Class Imbalance**: 86/14 split requires careful handling
2. **Missing Data**: Significant "Missing" labels in training set
3. **Runtime Constraints**: 9-hour limit for complex ML pipelines
4. **Memory Limitations**: Large document processing requirements
5. **Identifier Normalization**: DOI format conversion complexity

### Mitigation Strategies
1. **Balanced Sampling**: Use stratified sampling and class weights
2. **Fallback Mechanisms**: Multiple extraction methods for robustness
3. **Efficient Processing**: Sparse matrices and batch processing
4. **Comprehensive Testing**: Validate all identifier formats
5. **Error Handling**: Graceful degradation for edge cases

## Success Metrics

### Performance Targets
- **Minimum Viable**: F1 > 0.70 (baseline competitive)
- **Competitive**: F1 > 0.85 (top 30%)
- **Excellence**: F1 > 0.90 (top 10%)
- **Championship**: F1 > 0.95 (top 1-5%)

### Implementation Milestones
- [ ] **Phase 1**: Data pipeline and baseline model
- [ ] **Phase 2**: Advanced feature engineering
- [ ] **Phase 3**: Model optimization and ensembling
- [ ] **Phase 4**: Final validation and submission

---

**Next Document**: [Dataset Analysis](dataset_analysis.md) | [Implementation Log](implementation_log.md)
