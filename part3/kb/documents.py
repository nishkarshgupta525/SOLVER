"""Flipkart-style policy knowledge base. Each document is 2-4 sentences.
Chunked sentence-wise in part3/rag.py, with every chunk kept mapped back to its
parent document id for document-level retrieval scoring (see part3/retrieval_eval.py).
"""

DOCUMENTS = [
    {
        "id": "doc_return_apparel_footwear",
        "title": "Return window: Apparel & Footwear",
        "text": (
            "Apparel and footwear items can be returned within 30 days of delivery. "
            "The item must be unused, unwashed, and returned with all original tags and packaging intact. "
            "Innerwear, socks, and swimwear are excluded from returns for hygiene reasons."
        ),
    },
    {
        "id": "doc_return_electronics",
        "title": "Return window: Electronics",
        "text": (
            "Electronics such as phones, laptops, and accessories can be returned within 10 days of delivery. "
            "The product must be in its original condition with all accessories, manuals, and packaging. "
            "Physical damage or a missing IMEI/serial number will void return eligibility."
        ),
    },
    {
        "id": "doc_return_home",
        "title": "Return window: Home & Furniture",
        "text": (
            "Home and furniture items can be returned within 7 days of delivery. "
            "Large furniture returns require the item to be repacked in its original crate for reverse pickup. "
            "Assembled furniture that has been used is not eligible for return unless it is defective."
        ),
    },
    {
        "id": "doc_return_beauty",
        "title": "Return window: Beauty & Personal Care",
        "text": (
            "Beauty and personal care products are non-returnable once opened or used, for hygiene and safety reasons. "
            "Unopened, sealed beauty products can be returned within 7 days of delivery. "
            "Damaged or expired products received at delivery are eligible for replacement regardless of this rule."
        ),
    },
    {
        "id": "doc_cod_refund_timeline",
        "title": "COD refund timeline",
        "text": (
            "For Cash on Delivery (COD) orders, refunds are issued to the customer's bank account after the returned item passes a quality check. "
            "COD refunds typically take 7 to 10 business days from the date reverse pickup is completed. "
            "Customers must share valid bank account details for the COD refund to be processed."
        ),
    },
    {
        "id": "doc_prepaid_refund_timeline",
        "title": "Prepaid refund timeline",
        "text": (
            "For prepaid orders (card, UPI, wallet), refunds are issued to the original payment source. "
            "Prepaid refunds are typically credited within 2 to 5 business days after the returned item passes quality check. "
            "Wallet refunds are usually the fastest, often reflecting within 24 hours of approval."
        ),
    },
    {
        "id": "doc_delivery_sla_metro",
        "title": "Delivery SLA: Metro areas",
        "text": (
            "Orders shipped to major metro cities are typically delivered within 2 to 4 business days. "
            "Same-day or next-day delivery may be available for select pin codes and products. "
            "Delivery timelines can extend during high-demand sale periods."
        ),
    },
    {
        "id": "doc_delivery_sla_nonmetro",
        "title": "Delivery SLA: Non-metro & remote areas",
        "text": (
            "Orders shipped to non-metro and remote pin codes typically take 5 to 7 business days for delivery. "
            "Some remote locations may experience delays of up to 10 business days due to limited courier coverage. "
            "Customers can track real-time delivery estimates on the order tracking page."
        ),
    },
    {
        "id": "doc_reverse_pickup_eligibility",
        "title": "Reverse pickup eligibility",
        "text": (
            "Reverse pickup is available for pin codes serviceable by Flipkart's logistics network. "
            "The item must be unused, in original packaging, with all tags and accessories, for the pickup agent to accept it. "
            "If reverse pickup is refused at the doorstep due to a packaging or condition mismatch, the return request may be cancelled."
        ),
    },
    {
        "id": "doc_reverse_pickup_unavailable",
        "title": "Reverse pickup unavailable areas",
        "text": (
            "In pin codes where reverse pickup is not serviceable, customers are asked to self-ship the item to the designated return address. "
            "Self-shipping costs are reimbursed by Flipkart upon verification of the courier receipt. "
            "Customers should retain the courier tracking number until the refund is processed."
        ),
    },
    {
        "id": "doc_damaged_defective",
        "title": "Damaged or defective item policy",
        "text": (
            "Damaged, defective, or wrong items must be reported within 48 hours of delivery to be eligible for replacement or refund. "
            "Customers are asked to provide photos or a short video of the damaged item to speed up the claim. "
            "Replacement is offered where stock is available; otherwise a full refund is issued."
        ),
    },
    {
        "id": "doc_cancellation_policy",
        "title": "Order cancellation policy",
        "text": (
            "Orders can be cancelled free of charge any time before they are dispatched from the warehouse. "
            "Once an order is out for delivery, cancellation is no longer possible and the item must instead be returned after delivery. "
            "Cancelled prepaid orders are refunded to the original payment method within 5 to 7 business days."
        ),
    },
    {
        "id": "doc_exchange_policy",
        "title": "Size / color exchange policy",
        "text": (
            "Apparel and footwear items are eligible for a one-time size or color exchange within 30 days of delivery, subject to stock availability. "
            "The item must be unused with original tags for an exchange to be approved. "
            "If the requested size or color is out of stock, customers may opt for a refund instead."
        ),
    },
    {
        "id": "doc_large_appliance_install",
        "title": "Large appliance installation & return",
        "text": (
            "Large appliances such as refrigerators, washing machines, and air conditioners include free installation by an authorized technician. "
            "The return window for these products opens only after installation confirms a manufacturing defect. "
            "Uninstalled large appliances can be returned within 10 days of delivery."
        ),
    },
]
