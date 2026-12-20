-- 首次初始化数据卷时额外创建独立测试库
-- 第 1 步：SELECT 'CREATE DATABASE ...' 只是生成“建库语句”这段文本，并不会执行它
-- 第 2 步：WHERE NOT EXISTS 查询系统表 pg_database，确认测试库不存在才保留这一行结果
SELECT 'CREATE DATABASE customer_service_test'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'customer_service_test')\gexec
-- 第 3 步：上一行的 \gexec 是 psql 元命令：把查询结果当作 SQL 再执行一遍，因此才真正建库
