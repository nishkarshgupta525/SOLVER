"""Held-out calibration sets for the output-side groundedness guardrail.

IN_SCOPE  : questions the 14-document policy KB genuinely answers -> must be ANSWERED.
OUT_SCOPE : questions the KB does not cover -> must be REFUSED.

These drive part3/calibrate_guardrail.py, which grid-searches the two guardrail
thresholds in part3/guardrails.py. They are deliberately kept separate from the
Precision@3/Recall@3 answer key in part3/retrieval_eval.py.
"""

IN_SCOPE = [
    "How many days do I have to return apparel or footwear?",
    "How long does a COD refund take to process?",
    "What is the delivery SLA for non-metro areas?",
    "How long do I have to return a pair of shoes?",
    "How do I get a refund for a cash on delivery order?",
    "When will my order be delivered if I live in a small town far from the city?",
    "Can I get my furniture picked up if I want to return it?",
    "What if my product arrives damaged or broken?",
    "Can I exchange a shirt I bought for a different size?",
    "Can I cancel my order before it ships?",
    "What is the return window for electronics?",
    "Do you install large appliances?",
    "Can I return opened beauty products?",
    "How long do prepaid refunds take?",
    "Is reverse pickup available everywhere?",
    "What happens if my item is defective?",
    "How do I return a mobile phone?",
    "When is a return not accepted?",
]

OUT_SCOPE = [
    "What is Flipkart's policy for lunar deliveries to Mars?",
    "What is the warranty on a spaceship engine?",
    "How do I return a pet dinosaur?",
    "What's the weather like in Mumbai today?",
    "Who won the cricket world cup?",
    "What is the capital of France?",
    "Tell me a joke",
    "How do I hack the mainframe?",
    "What is the meaning of life?",
    "Can I buy a house on the moon?",
    "What is Flipkart's policy on interplanetary shipping?",
    "How much does a submarine cost?",
    "What's the risk for that order again?",
    "What was the probability?",
]
