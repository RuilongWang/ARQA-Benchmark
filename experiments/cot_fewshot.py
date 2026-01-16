lookup_table = '''
Table:
Header: ["€ million", "2015", "2014"]
Rows:
[["Gross cash flow", "4722.0", "17965.0"],
 ["Change in working capital", "15469.0", "2682.0"],
 ["Cash flows from operating activities", "20191.0", "20647.0"]]

Q: What was the gross cash flow in 2015?
A: To answer this, I locate the row labeled "Gross cash flow" and then read the value under the 2015 column. The table shows 4722.0, and the unit is € million. So the gross cash flow in 2015 was 4722.0 € million.

Final answer (JSON):
{
  "qa_id": "655d404026",
  "q_type": "lookup_table",
  "question": "What was the gross cash flow in 2015?",
  "answer_text": "4722.0 € million",
  "value": "4722.0",
  "value_canonical": 4722,
  "unit": "€ million",
  "evidence": {
    "table_id": "VW2015_Tb65d24",
    "row": "Gross cash flow",
    "col": "2015",
    "value": "4722.0"
  },
  "table_id": "VW2015_Tb65d24"
}

'''
lookup_text = '''

Text:
"The Commercial Vehicles/Power Engineering Business Area generated gross cash flow of €2.8 billion in the reporting period..."

Q: What was the gross cash flow in the Commercial Vehicles/Power Engineering Business Area in 2015?
A: I look for the part of the provided text that states the gross cash flow value. The sentence clearly says "generated gross cash flow of €2.8 billion", so that is the answer.

Final answer (JSON):
{
  "qa_id": "afe9b6f309",
  "q_type": "lookup_text",
  "question": "What was the gross cash flow in the Commercial Vehicles/Power Engineering Business Area in 2015?",
  "answer_text": "€2.8 billion",
  "evidence": {
    "para_id": "VW2015_Pfe29ae",
    "char_start": 0,
    "char_end": 97,
    "text": "The Commercial Vehicles/Power Engineering Business Area generated gross cash flow of €2.8 billion"
  },
  "table_id": "VW2015_T3b393d"
}
'''

arithmetic = '''
Table:
[["Gross cash flow", "2795.0", "2201.0"],
 ["Change in working capital", "810.0", "-1255.0"],
 ["Cash flows from operating activities", "3605.0", "946.0"],
 ["Cash flows from investing activities attributable to operating activities", "-2475.0", "-1534.0"],
 ["Net cash flow", "1129.0", "-588.0"]]

Header: ["€ million", "2015", "2014"]

Q: What is the percentage change in gross cash flow in the Commercial Vehicles/Power Engineering Business Area in 2015 compared to 2014?

A: First, I read the values for 2015 and 2014: 2795.0 and 2201.0. The change is 2795.0 − 2201.0 = 594. Then I divide 594 by 2201.0 to get around 0.27. Converting to a percentage gives 27%. So the percentage change is 27%.
Final answer (JSON):
{
  "qa_id": "292903ef00",
  "q_type": "arithmetic",
  "arith_type": "pct_change",
  "question": "What is the percentage change in gross cash flow in the Commercial Vehicles/Power Engineering Business Area in 2015 compared to 2014?",
  "answer_text": "27.0%",
  "answer_value": 27.0,
  "unit": "%",
  "program": [
    { "op": "read", "as": "gross_2015", "cell": { "table_id": "VW2015_T3b393d", "row": "Gross cash flow", "col": "2015", "value": "2795.0" }, "value": "2795.0" },
    { "op": "read", "as": "gross_2014", "cell": { "table_id": "VW2015_T3b393d", "row": "Gross cash flow", "col": "2014", "value": "2201.0" }, "value": "2201.0" },
    { "op": "sub", "inputs": [ "gross_2015", "gross_2014" ], "as": "numerator", "result": 594.0 },
    { "op": "div", "inputs": [ "numerator", "gross_2014" ], "as": "ratio", "result": 0.27 },
    { "op": "mul", "inputs": [ "ratio", 100 ], "as": "percentage", "result": 27.0 }
  ],
  "evidence": [
    { "table_id": "VW2015_T3b393d", "row": "Gross cash flow", "col": "2015", "value": "2795.0" },
    { "table_id": "VW2015_T3b393d", "row": "Gross cash flow", "col": "2014", "value": "2201.0" }
  ],
  "table_id": "VW2015_T3b393d"
}
'''

insight = '''
Table:
[["Deliveries (thousand units)", "5823.0", "6119.0", "-4.8"],
 ["Vehicle sales", "4424.0", "4583.0", "-3.5"],
 ["Production", "5898.0", "6156.0", "-4.2"],
 ["Sales revenue (€ million)", "106240.0", "99764.0", "6.5"],
 ["Operating result before special items", "2102.0", "2476.0", "-15.1"],
 ["as % of sales revenue", "2.0", "2.5", ""]]

Paragraph:
"In a continuously challenging market environment, the Volkswagen Passenger Cars brand delivered 5.8 million vehicles in the reporting period. The decrease of 4.8% year-on-year was attributable in particular to the markets in Brazil, China and Russia..."

Q: Analyze the factors that impacted on the Volkswagen Passenger Cars brand's financial performance in 2015.

A: First, I want to check the table to analyze the financial performance. The table shows that sales revenue increased from €99,764 million in 2014 to €106,240 million in 2015, a rise of 6.5%. However, operating profit decreased from €2,476 million to €2,102 million, a decline of 15.1%. Then, I want to check the text to find the factors that impacted the financial performance. The text explains that this drop in profit was caused by promotion activities related to the emissions issue. So revenue grew, but profit fell due to additional market-related costs.
Final answer (JSON):
{
    "qa_id": "e0138b014d",
    "q_type": "insight",
    "question": "Analyze the factors that impacted on the Volkswagen Passenger Cars brand's financial performance in 2015.",
    "gold_answer": {
    "answer": "Volkswagen Passenger Cars' sales revenue rose 6.5% to €106,240 million in 2015, but operating profit fell 15.1% from €2,476 million to €2,102 million due to market-related promotion activities stemming from the emissions issue and other factors.",
    "claims": [
        {
        "type": "table",
        "claim_text": "Sales revenue increased from €99,764 million in 2014 to €106,240 million in 2015 (↑6.5%).",
        "evidence": {
            "table_cells": [
            {
                "table_id": "VW2015_T19a389",
                "row": "Volkswagen Passenger Cars",
                "col": "SALES REVENUE 2014",
                "cell_text": "99764"
            },
            {
                "table_id": "VW2015_T19a389",
                "row": "Volkswagen Passenger Cars",
                "col": "SALES REVENUE 2015",
                "cell_text": "106240"
            }
            ]
        }
        },
        {
        "type": "table",
        "claim_text": "Operating profit decreased from €2,476 million in 2014 to €2,102 million in 2015 (↓15.1%).",
        "evidence": {
            "table_cells": [
            {
                "table_id": "VW2015_T19a389",
                "row": "Volkswagen Passenger Cars",
                "col": "OPERATING PROFIT 2014",
                "cell_text": "2476"
            },
            {
                "table_id": "VW2015_T19a389",
                "row": "Volkswagen Passenger Cars",
                "col": "OPERATING PROFIT 2015",
                "cell_text": "2102"
            }
            ]
        }
        },
        {
        "type": "text",
        "claim_text": "Market-related promotion activities resulting from the emissions issue negatively impacted the operating result.",
        "evidence": {
            "text_spans": [
            {
                "para_id": "VW2015_Ped3427",
                "char_start": 420,
                "char_end": 490,
                "text": "market-related promotion activities resulting from the emissions issue"
            }
            ]
        }
        }
    ]
    },
    "table_id": "VW2015_T19a389",
}
'''