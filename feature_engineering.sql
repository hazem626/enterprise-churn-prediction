WITH raw_deduped AS (
    -- 1. Deduplicate raw rows and exclude non-product codes (shipping, manual adjustments, fees)
    SELECT DISTINCT
        TRIM("Customer ID"::TEXT) AS customer_id,
        TRIM("Invoice"::TEXT) AS invoice,
        UPPER(TRIM("StockCode"::TEXT)) AS stock_code,
        TRIM("InvoiceDate"::TEXT) AS raw_invoice_date,
        "Quantity"::NUMERIC::INT AS quantity,
        "Price"::NUMERIC AS price,
        TRIM("Country"::TEXT) AS country
    FROM raw_retail
    WHERE "Customer ID" IS NOT NULL 
      AND TRIM("Customer ID"::TEXT) != ''
      AND "Price"::NUMERIC > 0
      AND UPPER(TRIM("StockCode"::TEXT)) NOT IN (
          'POST', 'DOT', 'M', 'MANUAL', 'BANK CHARGES', 'AMAZONFEE', 'CRUK', 'D', 'S', 'PADS'
      )
),
base_parsed AS (
    -- 2. Standardize timestamps (UK Retail DD/MM/YYYY + Excel serial dates) and flag cancellations
    SELECT 
        customer_id,
        invoice,
        stock_code,
        CASE 
            WHEN raw_invoice_date ~ '^[0-9]+(\.[0-9]+)?$' THEN 
                TIMESTAMP '1899-12-30' + (raw_invoice_date::NUMERIC * INTERVAL '1 day')
            WHEN raw_invoice_date LIKE '____-__-__%' THEN 
                raw_invoice_date::TIMESTAMP
            WHEN raw_invoice_date ~ '^[0-9]{1,2}/[0-9]{1,2}/[0-9]{4}' THEN 
                CASE 
                    -- If second token > 12, format must be MM/DD/YYYY; otherwise standard UK DD/MM/YYYY
                    WHEN SPLIT_PART(raw_invoice_date, '/', 2)::INT > 12 THEN TO_TIMESTAMP(raw_invoice_date, 'MM/DD/YYYY HH24:MI')
                    ELSE TO_TIMESTAMP(raw_invoice_date, 'DD/MM/YYYY HH24:MI')
                END
            ELSE NULL
        END AS invoice_dt,
        quantity,
        price,
        country,
        CASE WHEN invoice LIKE 'C%' OR quantity < 0 THEN 1 ELSE 0 END AS is_cancelled
    FROM raw_deduped
),
max_dataset_date AS (
    -- 3. Reference max timestamp in dataset
    SELECT MAX(invoice_dt) AS max_date
    FROM base_parsed
    WHERE is_cancelled = 0
      AND invoice_dt IS NOT NULL
),
snapshots AS (
    -- 4. Multi-snapshot temporal cutoffs for rolling training, OOT validation, and live batch scoring
    SELECT 'train_snap_1' AS snapshot_name, max_date - INTERVAL '270 days' AS cutoff_date, max_date - INTERVAL '180 days' AS target_end_date, TRUE AS has_target FROM max_dataset_date
    UNION ALL
    SELECT 'train_snap_2' AS snapshot_name, max_date - INTERVAL '180 days' AS cutoff_date, max_date - INTERVAL '90 days'  AS target_end_date, TRUE AS has_target FROM max_dataset_date
    UNION ALL
    SELECT 'oot_test'     AS snapshot_name, max_date - INTERVAL '90 days'  AS cutoff_date, max_date                       AS target_end_date, TRUE AS has_target FROM max_dataset_date
    UNION ALL
    SELECT 'live_scoring' AS snapshot_name, max_date                       AS cutoff_date, NULL::TIMESTAMP                AS target_end_date, FALSE AS has_target FROM max_dataset_date
),
country_mode AS (
    -- 5. Most frequent country per customer up to each snapshot cutoff
    SELECT DISTINCT ON (s.snapshot_name, b.customer_id)
        s.snapshot_name,
        b.customer_id,
        b.country
    FROM snapshots s
    JOIN base_parsed b ON b.invoice_dt <= s.cutoff_date
    WHERE b.is_cancelled = 0
    GROUP BY s.snapshot_name, b.customer_id, b.country
    ORDER BY s.snapshot_name, b.customer_id, COUNT(*) DESC, MAX(b.invoice_dt) DESC
),
returns_summary AS (
    -- 6. Cancellation rate and trailing-12-month cancelled amount up to cutoff
    SELECT 
        s.snapshot_name,
        b.customer_id,
        COUNT(DISTINCT CASE WHEN b.is_cancelled = 1 THEN b.invoice END)::NUMERIC / 
            NULLIF(COUNT(DISTINCT b.invoice), 0) AS return_rate,
        COALESCE(SUM(CASE WHEN b.is_cancelled = 1 AND b.invoice_dt > s.cutoff_date - INTERVAL '365 days' THEN ABS(b.quantity * b.price) ELSE 0 END), 0) AS trailing_12m_cancelled
    FROM snapshots s
    JOIN base_parsed b ON b.invoice_dt <= s.cutoff_date
    GROUP BY s.snapshot_name, b.customer_id
),
invoice_level_sales AS (
    -- 7. Aggregate completed purchases at the invoice level first
    SELECT 
        s.snapshot_name,
        b.customer_id,
        b.invoice,
        MIN(b.invoice_dt) AS invoice_dt,
        SUM(b.quantity * b.price) AS invoice_total,
        SUM(b.quantity) AS invoice_items
    FROM snapshots s
    JOIN base_parsed b ON b.invoice_dt <= s.cutoff_date
    WHERE b.is_cancelled = 0
      AND b.quantity > 0
    GROUP BY s.snapshot_name, b.customer_id, b.invoice
),
customer_invoice_agg AS (
    -- 8. Compute customer behavioral metrics (restricted to active base: recency <= 180 days)
    SELECT 
        i.snapshot_name,
        s.cutoff_date,
        s.target_end_date,
        s.has_target,
        i.customer_id,
        EXTRACT(DAY FROM (s.cutoff_date - MAX(i.invoice_dt)))::INT AS recency_days,
        COUNT(i.invoice) AS frequency,
        ROUND(SUM(CASE WHEN i.invoice_dt > s.cutoff_date - INTERVAL '365 days' THEN i.invoice_total ELSE 0 END), 2) AS trailing_12m_gross,
        ROUND(AVG(i.invoice_total), 2) AS avg_order_value,
        SUM(i.invoice_items) AS total_items_bought,
        EXTRACT(DAY FROM (MAX(i.invoice_dt) - MIN(i.invoice_dt)))::INT AS observed_purchase_span_days,
        CASE WHEN COUNT(i.invoice) = 1 THEN 1 ELSE 0 END AS is_one_time_buyer,
        CASE 
            WHEN COUNT(i.invoice) > 1 THEN 
                ROUND(EXTRACT(DAY FROM (MAX(i.invoice_dt) - MIN(i.invoice_dt)))::NUMERIC / (COUNT(i.invoice) - 1), 1)
            ELSE NULL
        END AS avg_days_between_orders
    FROM invoice_level_sales i
    JOIN snapshots s ON i.snapshot_name = s.snapshot_name
    GROUP BY i.snapshot_name, s.cutoff_date, s.target_end_date, s.has_target, i.customer_id
    -- Exclude long-lapsed customers (>180 days inactive) to avoid inflated AUC and non-actionable targets
    HAVING EXTRACT(DAY FROM (s.cutoff_date - MAX(i.invoice_dt)))::INT <= 180
),
product_diversity AS (
    -- 9. Count unique SKUs purchased per customer up to cutoff
    SELECT 
        s.snapshot_name,
        b.customer_id,
        COUNT(DISTINCT b.stock_code) AS unique_products
    FROM snapshots s
    JOIN base_parsed b ON b.invoice_dt <= s.cutoff_date
    WHERE b.is_cancelled = 0
      AND b.quantity > 0
    GROUP BY s.snapshot_name, b.customer_id
),
target_window AS (
    -- 10. Identify customers who repurchased within the 90-day post-cutoff target window
    SELECT DISTINCT 
        s.snapshot_name,
        b.customer_id
    FROM snapshots s
    JOIN base_parsed b 
      ON b.invoice_dt > s.cutoff_date 
     AND b.invoice_dt <= s.target_end_date
    WHERE s.has_target = TRUE
      AND b.is_cancelled = 0
      AND b.quantity > 0
)
SELECT 
    c.snapshot_name,
    c.cutoff_date::DATE AS cutoff_date,
    c.customer_id,
    COALESCE(cm.country, 'Unknown') AS country,
    c.recency_days,
    c.frequency,
    GREATEST(ROUND(c.trailing_12m_gross - COALESCE(r.trailing_12m_cancelled, 0), 2), 0) AS trailing_12m_spend,
    c.avg_order_value,
    c.total_items_bought,
    p.unique_products,
    c.observed_purchase_span_days,
    c.is_one_time_buyer,
    c.avg_days_between_orders,
    CASE 
        WHEN c.avg_days_between_orders IS NOT NULL AND c.avg_days_between_orders > 0 THEN
            ROUND(c.recency_days::NUMERIC / c.avg_days_between_orders, 2)
        ELSE NULL
    END AS recency_to_gap_ratio,
    ROUND(COALESCE(r.return_rate, 0), 4) AS return_rate,
    CASE 
        WHEN c.has_target = FALSE THEN NULL
        WHEN t.customer_id IS NULL THEN 1 
        ELSE 0 
    END AS is_churned
FROM customer_invoice_agg c
LEFT JOIN country_mode cm 
  ON c.snapshot_name = cm.snapshot_name AND c.customer_id = cm.customer_id
LEFT JOIN product_diversity p 
  ON c.snapshot_name = p.snapshot_name AND c.customer_id = p.customer_id
LEFT JOIN returns_summary r 
  ON c.snapshot_name = r.snapshot_name AND c.customer_id = r.customer_id
LEFT JOIN target_window t 
  ON c.snapshot_name = t.snapshot_name AND c.customer_id = t.customer_id
ORDER BY c.snapshot_name, c.customer_id;