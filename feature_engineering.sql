WITH base_parsed AS (
    -- 1. تنظيف مبدئي مع الإبقاء على الفواتير الملغاة (C%) لحساب معدل المرتجعات
    SELECT 
        "Customer ID"::TEXT AS customer_id,
        "Invoice"::TEXT AS invoice,
        "StockCode"::TEXT AS stock_code,
        CASE 
            WHEN "InvoiceDate"::TEXT ~ '^[0-9]+(\.[0-9]+)?$' THEN 
                TIMESTAMP '1899-12-30' + ("InvoiceDate"::NUMERIC * INTERVAL '1 day')
            WHEN "InvoiceDate"::TEXT LIKE '____-__-__%' THEN 
                "InvoiceDate"::TIMESTAMP
            WHEN "InvoiceDate"::TEXT ~ '^[0-9]{1,2}/[0-9]{1,2}/[0-9]{4}' AND SPLIT_PART("InvoiceDate"::TEXT, '/', 1)::INT <= 12 THEN 
                TO_TIMESTAMP("InvoiceDate"::TEXT, 'MM/DD/YYYY HH24:MI')
            ELSE 
                TO_TIMESTAMP("InvoiceDate"::TEXT, 'DD/MM/YYYY HH24:MI')
        END AS invoice_dt,
        "Quantity"::NUMERIC::INT AS quantity,
        "Price"::NUMERIC AS price,
        "Country"::TEXT AS country,
        CASE WHEN "Invoice"::TEXT LIKE 'C%' OR "Quantity"::NUMERIC < 0 THEN 1 ELSE 0 END AS is_cancelled
    FROM raw_retail
    WHERE "Customer ID" IS NOT NULL 
      AND "Customer ID"::TEXT != ''
      AND "Price"::NUMERIC > 0
),
date_bounds AS (
    -- 2. تحديد تاريخ القطع (آخر 90 يوم للهدف)
    SELECT 
        MAX(invoice_dt) AS max_date,
        MAX(invoice_dt) - INTERVAL '90 days' AS cutoff_date
    FROM base_parsed
    WHERE is_cancelled = 0
),
returns_summary AS (
    -- 3. حساب معدل المرتجعات لكل عميل في فترة التدريب
    SELECT 
        b.customer_id,
        COUNT(DISTINCT CASE WHEN b.is_cancelled = 1 THEN b.invoice END)::NUMERIC / 
        NULLIF(COUNT(DISTINCT b.invoice), 0) AS return_rate
    FROM base_parsed b
    CROSS JOIN date_bounds d
    WHERE b.invoice_dt <= d.cutoff_date
    GROUP BY b.customer_id
),
feature_window AS (
    -- 4. حساب مؤشرات RFM + الميزات السلوكية الجديدة من المبيعات الناجحة فقط
    SELECT 
        b.customer_id,
        MAX(b.country) AS country,
        EXTRACT(DAY FROM (d.cutoff_date - MAX(b.invoice_dt)))::INT AS recency_days,
        COUNT(DISTINCT b.invoice) AS frequency,
        ROUND(SUM(b.quantity * b.price), 2) AS monetary_value,
        ROUND(AVG(b.quantity * b.price), 2) AS avg_order_value,
        SUM(b.quantity) AS total_items_bought,
        -- الميزات الجديدة:
        COUNT(DISTINCT b.stock_code) AS unique_products,
        EXTRACT(DAY FROM (MAX(b.invoice_dt) - MIN(b.invoice_dt)))::INT AS customer_tenure_days,
        CASE 
            WHEN COUNT(DISTINCT b.invoice) > 1 THEN 
                ROUND(EXTRACT(DAY FROM (MAX(b.invoice_dt) - MIN(b.invoice_dt)))::NUMERIC / (COUNT(DISTINCT b.invoice) - 1), 1)
            ELSE -1 -- قيمة مميزة للعميل اللي اشترى مرة واحدة فقط
        END AS avg_days_between_orders
    FROM base_parsed b
    CROSS JOIN date_bounds d
    WHERE b.invoice_dt <= d.cutoff_date
      AND b.is_cancelled = 0
      AND b.quantity > 0
    GROUP BY b.customer_id, d.cutoff_date
),
target_window AS (
    -- 5. تحديد من عاد للشراء في آخر 90 يوماً
    SELECT DISTINCT b.customer_id
    FROM base_parsed b
    CROSS JOIN date_bounds d
    WHERE b.invoice_dt > d.cutoff_date
      AND b.is_cancelled = 0
      AND b.quantity > 0
)
SELECT 
    f.customer_id,
    f.country,
    f.recency_days,
    f.frequency,
    f.monetary_value,
    f.avg_order_value,
    f.total_items_bought,
    f.unique_products,
    f.customer_tenure_days,
    f.avg_days_between_orders,
    ROUND(COALESCE(r.return_rate, 0), 4) AS return_rate,
    PERCENT_RANK() OVER (ORDER BY f.monetary_value) AS spending_percentile,
    NTILE(4) OVER (ORDER BY f.monetary_value) AS spending_quartile,
    CASE 
        WHEN t.customer_id IS NULL THEN 1 
        ELSE 0 
    END AS is_churned
FROM feature_window f
LEFT JOIN returns_summary r ON f.customer_id = r.customer_id
LEFT JOIN target_window t ON f.customer_id = t.customer_id;