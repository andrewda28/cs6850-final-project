# SYSEN 5650: Multi_Agent Coding Approach
Shared Python infrastructure for the multi_agent subsection of the Cornell SYSEN 5650 final research project comparing ICD diagnosis-code classification, 
diagnosis + one LLM, diagnosis + multiple LLM roles, and adaptive escalation. This subsection of the repository currently contains fully synthetic 
fixtures and research scaffolds only. No MIMIC data, clinical ICD definitions, human-labeled HW1 records, or experimental findings are included. 
## Plan
This approach utilizes a segmented approach to predict a patients diagnosis. Firstly four model/agents are called in parallel to create a percentage prediction for their segment as shown below: 
| Model/Agent | Data Source | Responsibility |
| --- | --- | --- |
| `Procedures_Agent` | procedures? | Gives recommendation based on procedures data |
| `Medications_Agent` | prescriptions, pharmacy, emar, and emar details | Gives reccomendations based on medication data |
| `Imaging_Agent` | radiology & radiology_details | Gives a recommendation based on only the imaging data |  
| `Notes_Agent` | discharge & discharge_details | Gives a recommendation based on the full notes |

Secondly a "Doctor" model/agent takes the four resulting predictions and weights their combined scoring to give a recommendation with reasoning. 
