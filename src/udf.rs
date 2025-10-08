use std::sync::Arc;

use datafusion::{
    arrow::{
        array::{self, Array as _},
        datatypes::{
            DataType, Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type,
            UInt64Type,
        },
        error::ArrowError,
    },
    common::cast::as_string_array,
    error::DataFusionError,
    logical_expr::{ColumnarValue, ScalarUDFImpl, Signature, Volatility},
    prelude::SessionContext,
};
use num_traits::FromBytes;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum IntType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
}

/// A scalar UDF that converts a hex string (starting with `x`) to an integer.
///
/// This is actually multiple UDFs, with the following names:
///
/// ```no_test
/// _hex_to_tinyint
/// _hex_to_tinyint_unsigned
/// _hex_to_smallint
/// _hex_to_smallint_unsigned
/// _hex_to_int
/// _hex_to_int_unsigned
/// _hex_to_bigint
/// _hex_to_bigint_unsigned
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct HexToInt(pub(crate) Signature, pub(crate) IntType);

impl HexToInt {
    pub(crate) fn new(width: IntType) -> Self {
        HexToInt(
            Signature::exact(vec![DataType::Utf8], Volatility::Immutable),
            width,
        )
    }
}

impl ScalarUDFImpl for HexToInt {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn name(&self) -> &str {
        match self.1 {
            IntType::I8 => "_hex_to_tinyint",
            IntType::U8 => "_hex_to_tinyint_unsigned",
            IntType::I16 => "_hex_to_smallint",
            IntType::U16 => "_hex_to_smallint_unsigned",
            IntType::I32 => "_hex_to_int",
            IntType::U32 => "_hex_to_int_unsigned",
            IntType::I64 => "_hex_to_bigint",
            IntType::U64 => "_hex_to_bigint_unsigned",
        }
    }

    fn signature(&self) -> &Signature {
        &self.0
    }

    fn return_type(&self, _arg_types: &[DataType]) -> datafusion::error::Result<DataType> {
        match self.1 {
            IntType::U8 => Ok(DataType::UInt8),
            IntType::I8 => Ok(DataType::Int8),
            IntType::U16 => Ok(DataType::UInt16),
            IntType::I16 => Ok(DataType::Int16),
            IntType::U32 => Ok(DataType::UInt32),
            IntType::I32 => Ok(DataType::Int32),
            IntType::U64 => Ok(DataType::UInt64),
            IntType::I64 => Ok(DataType::Int64),
        }
    }

    fn invoke_with_args(
        &self,
        args: datafusion::logical_expr::ScalarFunctionArgs,
    ) -> Result<ColumnarValue, DataFusionError> {
        let args = ColumnarValue::values_to_arrays(&args.args)?;
        let input = as_string_array(&args[0])?;
        let arr = match self.1 {
            IntType::U8 => decode::<u8, UInt8Type>(input),
            IntType::I8 => decode::<i8, Int8Type>(input),
            IntType::U16 => decode::<u16, UInt16Type>(input),
            IntType::I16 => decode::<i16, Int16Type>(input),
            IntType::U32 => decode::<u32, UInt32Type>(input),
            IntType::I32 => decode::<i32, Int32Type>(input),
            IntType::U64 => decode::<u64, UInt64Type>(input),
            IntType::I64 => decode::<i64, Int64Type>(input),
        };

        let res = arr.map_err(|e| match e {
            hex::FromHexError::InvalidHexCharacter { .. } => DataFusionError::ArrowError(
                Box::new(ArrowError::InvalidArgumentError(e.to_string())),
                None,
            ),
            // We handle both of these cases in [decode].
            hex::FromHexError::OddLength | hex::FromHexError::InvalidStringLength => {
                unreachable!("invalid hex string: {e:?}")
            }
        })?;

        Ok(ColumnarValue::from(res))
    }
}

#[allow(single_use_lifetimes)]
fn decode<'a, T, AT>(input: &array::StringArray) -> Result<array::ArrayRef, hex::FromHexError>
where
    AT: array::ArrowPrimitiveType<Native = T>,
    T: FromBytes,
    for<'b> &'b <T as FromBytes>::Bytes: Sized + TryFrom<&'b [u8], Error: std::fmt::Debug>,
{
    // Int types should always have a bit width associated.
    let expected_out_len = AT::DATA_TYPE.primitive_width().unwrap();
    let expected_in_len = expected_out_len * 2;

    // Used for short/odd inputs.
    let mut scratch_in = [b'0'; 16];
    let mut scratch_out = [0_u8; 8];

    let mut arr: array::PrimitiveBuilder<AT> = array::PrimitiveArray::builder(input.len());
    for s in input {
        let Some(s) = s else {
            arr.append_null();
            continue;
        };

        // Skip 'x' prefix.
        let buf = if s.starts_with('x') || s.starts_with('X') {
            &s.as_bytes()[1..]
        } else {
            return Err(hex::FromHexError::InvalidHexCharacter {
                c: s.chars().next().unwrap_or_default(),
                index: 0,
            });
        };

        let input = if buf.len() < expected_in_len || buf.len() % 2 != 0 {
            // Copy to a scratch buffer so that we can normalize the input.
            let scratch_in = &mut scratch_in[..expected_in_len];
            scratch_in.fill(b'0');

            let n = buf.len().min(expected_in_len);
            scratch_in[..n].copy_from_slice(&buf[..n]);

            scratch_in
        } else {
            &buf[..expected_in_len]
        };

        hex::decode_to_slice(input, &mut scratch_out[..expected_out_len]).map_err(|mut e| {
            if let hex::FromHexError::InvalidHexCharacter { ref mut index, .. } = e {
                // Account for the 'x' prefix.
                *index += 1;
            }

            e
        })?;

        // Conversions like `&scratch_out[..2].try_into::<[u8; 2]>()` never fail.
        let bytes: &<T as FromBytes>::Bytes =
            (&scratch_out[..expected_out_len]).try_into().unwrap();
        let v = T::from_be_bytes(bytes);
        arr.append_value(v);
    }

    Ok(Arc::new(arr.finish()))
}

/// Registers the following udfs:
///
/// ```no_test
/// _hex_to_tinyint
/// _hex_to_tinyint_unsigned
/// _hex_to_smallint
/// _hex_to_smallint_unsigned
/// _hex_to_int
/// _hex_to_int_unsigned
/// _hex_to_bigint
/// _hex_to_bigint_unsigned
/// ```
pub fn register_hex_to_int_udfs(ctx: &SessionContext) {
    ctx.register_udf(HexToInt::new(IntType::U8).into());
    ctx.register_udf(HexToInt::new(IntType::I8).into());
    ctx.register_udf(HexToInt::new(IntType::U16).into());
    ctx.register_udf(HexToInt::new(IntType::I16).into());
    ctx.register_udf(HexToInt::new(IntType::U32).into());
    ctx.register_udf(HexToInt::new(IntType::I32).into());
    ctx.register_udf(HexToInt::new(IntType::U64).into());
    ctx.register_udf(HexToInt::new(IntType::I64).into());
}

#[cfg(test)]
#[allow(overflowing_literals)]
mod test {
    use super::*;
    use datafusion::arrow::datatypes::ArrowPrimitiveType;

    async fn test<AT: ArrowPrimitiveType>(
        sql: &str,
        expected: Result<Option<AT::Native>, DataFusionError>,
    ) where
        AT::Native: std::fmt::Debug + PartialEq,
    {
        let ctx = SessionContext::new();
        register_hex_to_int_udfs(&ctx);

        let actual = match ctx.sql(sql).await {
            Ok(df) => match df.collect().await {
                Ok(batches) => {
                    let arr = batches[0]
                        .column(0)
                        .as_any()
                        .downcast_ref::<array::PrimitiveArray<AT>>()
                        .unwrap();

                    if arr.is_null(0) {
                        Ok(None)
                    } else {
                        Ok(Some(arr.value(0)))
                    }
                }
                Err(e) => Err(e),
            },
            Err(e) => Err(e),
        };

        if let Err(e) = &expected {
            assert!(
                actual.is_err(),
                "expected: {e:?}, actual: Ok({:?}), sql: {sql}",
                actual.unwrap()
            );

            let expected_err = e.to_string();
            let actual_err = actual.err().unwrap().to_string();
            assert_eq!(
                expected_err, actual_err,
                "expected: {expected_err}, actual: {actual_err}, sql: {sql}"
            );
        } else {
            assert!(
                actual.is_ok(),
                "expected: {expected:?}, actual: Err({:?}), sql: {sql}",
                actual.err().unwrap()
            );

            let expected = expected.unwrap();
            let actual = actual.unwrap();
            assert_eq!(
                expected, actual,
                "expected: {expected:?}, actual: {actual:?}, sql: {sql}"
            );
        }
    }

    #[tokio::test]
    async fn hex_to_tinyint_unsigned() -> anyhow::Result<()> {
        let test_cases = [
            ("x00", Ok(Some(0x00))),
            ("x01", Ok(Some(0x01))),
            ("xffffffff", Ok(Some(0xff))),
            ("x8", Ok(Some(0x80))),
            (
                "abcd",
                Err(DataFusionError::ArrowError(
                    Box::new(ArrowError::InvalidArgumentError(
                        "Invalid character 'a' at position 0".to_string(),
                    )),
                    None,
                )),
            ),
            (
                "xxxx",
                Err(DataFusionError::ArrowError(
                    Box::new(ArrowError::InvalidArgumentError(
                        "Invalid character 'x' at position 1".to_string(),
                    )),
                    None,
                )),
            ),
        ];

        for (input, expected) in test_cases {
            let sql = format!("select _hex_to_tinyint_unsigned('{input}')");
            test::<UInt8Type>(&sql, expected).await;
        }

        test::<UInt8Type>("select _hex_to_tinyint_unsigned(null)", Ok(None)).await;

        Ok(())
    }

    #[tokio::test]
    async fn hex_to_tinyint() -> anyhow::Result<()> {
        let test_cases = [
            ("x00", Ok(Some(0x00))),
            ("x01", Ok(Some(0x01))),
            ("x7f", Ok(Some(0x7f))),
            ("xff", Ok(Some(0xff))),
            ("x80", Ok(Some(0x80))),
            ("x8", Ok(Some(0x80))),
            (
                "abcd",
                Err(DataFusionError::ArrowError(
                    Box::new(ArrowError::InvalidArgumentError(
                        "Invalid character 'a' at position 0".to_string(),
                    )),
                    None,
                )),
            ),
            (
                "xxxx",
                Err(DataFusionError::ArrowError(
                    Box::new(ArrowError::InvalidArgumentError(
                        "Invalid character 'x' at position 1".to_string(),
                    )),
                    None,
                )),
            ),
        ];

        for (input, expected) in test_cases {
            let sql = format!("select _hex_to_tinyint('{input}')");
            test::<Int8Type>(&sql, expected).await;
        }

        test::<Int8Type>("select _hex_to_tinyint(null)", Ok(None)).await;

        Ok(())
    }

    #[tokio::test]
    async fn hex_to_smallint_unsigned() -> anyhow::Result<()> {
        let test_cases = [
            ("x0000", Ok(Some(0x0000))),
            ("x0001", Ok(Some(0x0001))),
            ("xffff", Ok(Some(0xffff))),
            ("xffffffffff", Ok(Some(0xffff))),
            ("x0100", Ok(Some(0x0100))),
            ("x8", Ok(Some(0x8000))),
            (
                "abcd",
                Err(DataFusionError::ArrowError(
                    Box::new(ArrowError::InvalidArgumentError(
                        "Invalid character 'a' at position 0".to_string(),
                    )),
                    None,
                )),
            ),
            (
                "xxxx",
                Err(DataFusionError::ArrowError(
                    Box::new(ArrowError::InvalidArgumentError(
                        "Invalid character 'x' at position 1".to_string(),
                    )),
                    None,
                )),
            ),
        ];

        for (input, expected) in test_cases {
            let sql = format!("select _hex_to_smallint_unsigned('{input}')");
            test::<UInt16Type>(&sql, expected).await;
        }

        test::<UInt16Type>("select _hex_to_smallint_unsigned(null)", Ok(None)).await;

        Ok(())
    }

    #[tokio::test]
    async fn hex_to_smallint() -> anyhow::Result<()> {
        let test_cases = [
            ("x0000", Ok(Some(0x0000))),
            ("x0001", Ok(Some(0x0001))),
            ("x7fff", Ok(Some(0x7fff))),
            ("xffff", Ok(Some(0xffff))),
            ("x8000", Ok(Some(0x8000))),
            ("x0100", Ok(Some(0x0100))),
            ("x8", Ok(Some(0x8000))),
            (
                "abcd",
                Err(DataFusionError::ArrowError(
                    Box::new(ArrowError::InvalidArgumentError(
                        "Invalid character 'a' at position 0".to_string(),
                    )),
                    None,
                )),
            ),
            (
                "xxxx",
                Err(DataFusionError::ArrowError(
                    Box::new(ArrowError::InvalidArgumentError(
                        "Invalid character 'x' at position 1".to_string(),
                    )),
                    None,
                )),
            ),
        ];

        for (input, expected) in test_cases {
            let sql = format!("select _hex_to_smallint('{input}')");
            test::<Int16Type>(&sql, expected).await;
        }

        test::<Int16Type>("select _hex_to_smallint(null)", Ok(None)).await;

        Ok(())
    }

    #[tokio::test]
    async fn hex_to_int_unsigned() -> anyhow::Result<()> {
        let test_cases = [
            ("x00000000", Ok(Some(0x00000000))),
            ("x00000001", Ok(Some(0x00000001))),
            ("xffffffff", Ok(Some(0xffffffff))),
            ("xffffffffffffffff", Ok(Some(0xffffffff))),
            ("x00010000", Ok(Some(0x00010000))),
            ("x8", Ok(Some(0x80000000))),
            (
                "abcd",
                Err(DataFusionError::ArrowError(
                    Box::new(ArrowError::InvalidArgumentError(
                        "Invalid character 'a' at position 0".to_string(),
                    )),
                    None,
                )),
            ),
            (
                "xxxx",
                Err(DataFusionError::ArrowError(
                    Box::new(ArrowError::InvalidArgumentError(
                        "Invalid character 'x' at position 1".to_string(),
                    )),
                    None,
                )),
            ),
        ];

        for (input, expected) in test_cases {
            let sql = format!("select _hex_to_int_unsigned('{input}')");
            test::<UInt32Type>(&sql, expected).await;
        }

        test::<UInt32Type>("select _hex_to_int_unsigned(null)", Ok(None)).await;

        Ok(())
    }

    #[tokio::test]
    async fn hex_to_int() -> anyhow::Result<()> {
        let test_cases = [
            ("x00000000", Ok(Some(0x00000000))),
            ("x00000001", Ok(Some(0x00000001))),
            ("x7fffffff", Ok(Some(0x7fffffff))),
            ("xffffffff", Ok(Some(0xffffffff))),
            ("x80000000", Ok(Some(0x80000000))),
            ("x00010000", Ok(Some(0x00010000))),
            ("x8", Ok(Some(0x80000000))),
            (
                "abcd",
                Err(DataFusionError::ArrowError(
                    Box::new(ArrowError::InvalidArgumentError(
                        "Invalid character 'a' at position 0".to_string(),
                    )),
                    None,
                )),
            ),
            (
                "xxxx",
                Err(DataFusionError::ArrowError(
                    Box::new(ArrowError::InvalidArgumentError(
                        "Invalid character 'x' at position 1".to_string(),
                    )),
                    None,
                )),
            ),
        ];

        for (input, expected) in test_cases {
            let sql = format!("select _hex_to_int('{input}')");
            test::<Int32Type>(&sql, expected).await;
        }

        test::<Int32Type>("select _hex_to_int(null)", Ok(None)).await;

        Ok(())
    }

    #[tokio::test]
    async fn hex_to_bigint_unsigned() -> anyhow::Result<()> {
        let test_cases = [
            ("x0000000000000000", Ok(Some(0x0000000000000000))),
            ("x0000000000000001", Ok(Some(0x0000000000000001))),
            ("xffffffffffffffff", Ok(Some(0xffffffffffffffff))),
            ("xffffffffffffffffffffffffff", Ok(Some(0xffffffffffffffff))),
            ("x0000000100000000", Ok(Some(0x0000000100000000))),
            ("x8", Ok(Some(0x8000000000000000))),
            (
                "abcd",
                Err(DataFusionError::ArrowError(
                    Box::new(ArrowError::InvalidArgumentError(
                        "Invalid character 'a' at position 0".to_string(),
                    )),
                    None,
                )),
            ),
            (
                "xxxx",
                Err(DataFusionError::ArrowError(
                    Box::new(ArrowError::InvalidArgumentError(
                        "Invalid character 'x' at position 1".to_string(),
                    )),
                    None,
                )),
            ),
        ];

        for (input, expected) in test_cases {
            let sql = format!("select _hex_to_bigint_unsigned('{input}')");
            test::<UInt64Type>(&sql, expected).await;
        }

        test::<UInt64Type>("select _hex_to_bigint_unsigned(null)", Ok(None)).await;

        Ok(())
    }

    #[tokio::test]
    async fn hex_to_bigint() -> anyhow::Result<()> {
        let test_cases = [
            ("x0000000000000000", Ok(Some(0x0000000000000000))),
            ("x0000000000000001", Ok(Some(0x0000000000000001))),
            ("x7fffffffffffffff", Ok(Some(0x7fffffffffffffff))),
            ("xffffffffffffffff", Ok(Some(0xffffffffffffffff))),
            ("x8000000000000000", Ok(Some(0x8000000000000000))),
            ("x0000000100000000", Ok(Some(0x0000000100000000))),
            ("x8", Ok(Some(0x8000000000000000))),
            (
                "abcd",
                Err(DataFusionError::ArrowError(
                    Box::new(ArrowError::InvalidArgumentError(
                        "Invalid character 'a' at position 0".to_string(),
                    )),
                    None,
                )),
            ),
            (
                "xxxx",
                Err(DataFusionError::ArrowError(
                    Box::new(ArrowError::InvalidArgumentError(
                        "Invalid character 'x' at position 1".to_string(),
                    )),
                    None,
                )),
            ),
        ];

        for (input, expected) in test_cases {
            let sql = format!("select _hex_to_bigint('{input}')");
            test::<Int64Type>(&sql, expected).await;
        }

        test::<Int64Type>("select _hex_to_bigint(null)", Ok(None)).await;

        Ok(())
    }
}
