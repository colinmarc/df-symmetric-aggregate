#![allow(dead_code)]

mod udf;

const S3_BUCKET_NAME: &str = "bauplan-openlake-db87a23";
const S3_BUCKET_REGION: &str = "us-east-1";

#[cfg(test)]
mod test {
    use std::sync::Arc;

    use super::*;
    use anyhow::Context as _;
    use datafusion::{execution::object_store::ObjectStoreUrl, prelude::*};
    use object_store::aws::AmazonS3Builder;

    #[tokio::test]
    async fn symmetric_aggregate() -> anyhow::Result<()> {
        let sql = r#"
            SELECT (
                COALESCE(
                    (
                            SUM(DISTINCT
                                    (CAST(FLOOR(COALESCE( o_totalprice , 0) * 1000000) AS DECIMAL(65,0)))
                                +   _hex_to_bigint('x' || MD5( l_orderkey::varchar ))::DECIMAL(65,0)
                                *   18446744073709551616
                                +   _hex_to_bigint('x' || SUBSTR(MD5( l_orderkey::varchar ) , 17))::DECIMAL(65,0)
                            )
                        -   SUM(DISTINCT
                                    _hex_to_bigint('x' || MD5( l_orderkey::varchar ))::DECIMAL(65,0)
                                *   18446744073709551616
                                +   _hex_to_bigint('x' || SUBSTR(MD5( l_orderkey::varchar ), 17))::DECIMAL(65,0)
                            )
                    ) / 1000000, 0) -- coalesce
            ) / COUNT(DISTINCT l_orderkey) as average_total
            FROM orders left join lineitem on (l_orderkey = o_orderkey)
        "#;

        let ctx = SessionContext::new();

        // Set up the S3 bucket.
        let store = AmazonS3Builder::new()
            .with_skip_signature(true)
            .with_region(S3_BUCKET_REGION)
            .with_bucket_name(S3_BUCKET_NAME)
            .build()
            .unwrap();
        let url = ObjectStoreUrl::parse(format!("s3://{S3_BUCKET_NAME}/")).unwrap();
        ctx.register_object_store(url.as_ref(), Arc::new(store));

        // These are tpch tables in Bauplan's open datalake.
        ctx.register_parquet("orders", "s3://bauplan-openlake-db87a23/iceberg/tpch_1/orders_184f3090-69c2-4a4e-80de-c207d6d3dd9f/data/", Default::default()).await?;
        ctx.register_parquet("lineitem", "s3://bauplan-openlake-db87a23/iceberg/tpch_1/lineitem_8e44f3dc-74a6-4dcd-bab6-a4dfea8fc626/data/", Default::default()).await?;

        // This registers to _hex_to_bigint implementation.
        udf::register_hex_to_int_udfs(&ctx);

        let mut output: Option<String> = None;

        for i in 0..3 {
            let df = ctx.sql(sql).await.context("failed to parse sql")?;
            if output.is_none() {
                println!("plan:\n");
                println!("{}\n", df.logical_plan().display_indent());
            }

            let res = df.collect().await.context("execution failed")?;

            let res = datafusion::arrow::util::pretty::pretty_format_batches(&res)?
                .to_string()
                .split('\n')
                .nth(3)
                .unwrap()
                .trim_matches([' ', '|'])
                .to_owned();

            if let Some(o) = &output {
                println!("attempt {i} vs 0:");
                assert_eq!(o, &res);
            } else {
                output = Some(res);
            }
        }

        Ok(())
    }
}
