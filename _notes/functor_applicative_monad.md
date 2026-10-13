---
layout: post
title: 从 Functor、Applicative 到 Monad：组合带上下文的计算
tags: haskell functional-programming functor applicative monad
featured: true
date: 2026-10-12
---

## 从 Maybe 出发：为什么不能直接调用普通函数

以Haskell 的 `Maybe` 为例理解三个逐步增强的组合接口：

| 接口        | 核心操作              | 解决的问题                                         |
|-------------|-----------------------|----------------------------------------------------|
| Functor     | `fmap`                | 在上下文中变换结果                                 |
| Applicative | `pure`、`<*>`         | 组合多个输入计算的结果，输入计算之间不需要结果依赖 |
| Monad       | `pure`、`>>=`（bind） | 根据前一步的结果决定后续计算                       |

这里的“上下文”是一个便于理解的统称，不一定是容器：`Maybe a` 表示可能缺失的结果，`[a]` 表示多个候选结果，`IO a` 表示一个执行后产生 `a` 的动作。三者抽象的是**如何组合计算**。接口与实例的正式定义可参见 [Haskell 库文档中的 Functor 和 Monad](https://downloads.haskell.org/~ghc/9.12.1/docs/libraries/base-4.21.0.0-8e62/Control-Monad.html)及 [Applicative](https://downloads.haskell.org/~ghc/9.12.1/docs/libraries/base-4.21.0.0-8e62/Control-Applicative.html)。

`Maybe` 可以用下面的定义理解。它已经由标准库提供，普通程序不需要重复定义：

```haskell
data Maybe a = Nothing | Just a
```

`Just 5` 是有结果，`Nothing` 是没有结果；`Maybe Int` 和 `Int` 是不同的类型。比如，下面这个函数把整数零视为失败，其余整数都可以取倒数：

```haskell
safeReciprocal :: Int -> Maybe Double
safeReciprocal 0 = Nothing
safeReciprocal n = Just (1 / fromIntegral n)
```

`safeReciprocal 4` 的结果是 `Just 0.25`，`safeReciprocal 0` 的结果是 `Nothing`。调用者不能把 `Maybe Double` 直接传给要求 `Double` 的函数，否则就忽略了缺失的可能性。手写模式匹配可以处理，但当程序有很多步骤时，我们希望复用这种处理规则。`Maybe` 的定义和实例可参见 [Data.Maybe](https://downloads.haskell.org/~ghc/9.12.1/docs/libraries/base-4.21.0.0-8e62/Data-Maybe.html)。

## 三种组合方式：变换、应用与依赖

下面用同一条计算主线逐步增加需求：**解析一个整数并加一 → 解析两个整数并相加 → 根据两数之和安全地取倒数**。每一步都保留解析失败的可能性，因此结果仍用 `Maybe` 表示。

“不使用接口”的对照不是丢掉 `Maybe`，而是手写模式匹配来处理它；使用接口后，失败传播的规则由实例统一负责，业务代码只描述如何组合计算。下面的示例共用导入 `import Text.Read (readMaybe)`，以及前文的 `safeReciprocal`。

### Functor：变换结果，不改变结构

#### 标准接口：把普通函数应用到上下文中的结果

```haskell
fmap :: Functor f => (a -> b) -> f a -> f b
```

**Functor 解决的是：已有一个带上下文的结果，如何应用普通函数。** 它接收普通函数 `a -> b`，将其提升成 `f a -> f b`；如何处理上下文，由具体类型的实例决定。`f` 是类型构造器，例如 `Maybe`，不是这里要应用的普通函数。`<$>` 是 `fmap` 的中缀写法。

这里的“不改变结构”对 `Maybe` 意味着：`Nothing` 仍然是 `Nothing`，`Just` 仍然是 `Just`，只是其中的值及其类型可以变化；对列表则是保留元素的位置和数量。它并不意味着 Functor 一定是一个能取出元素的盒子。

#### Maybe 实现与对照：解析一个整数，再加一

`Maybe` 的 `fmap` 可以用下面的专用函数说明。缺失时保留缺失，有值时才应用传入的函数：

```haskell
mapMaybe :: (a -> b) -> Maybe a -> Maybe b
mapMaybe g Nothing  = Nothing
mapMaybe g (Just x) = Just (g x)
```

假设输入是字符串，需要先解析，再把整数加一。不使用 Functor 接口时，业务函数必须自行处理两种情况：

```haskell
incrementInputManual :: String -> Maybe Int
incrementInputManual s =
    case readMaybe s of
        Nothing -> Nothing
        Just x  -> Just (x + 1)
```

使用 Functor 后，同一段业务逻辑可以写成：

```haskell
incrementInput :: String -> Maybe Int
incrementInput s = fmap (+1) (readMaybe s)
```

这里也可以写成 `(+1) <$> readMaybe s`，或者用专用实现 `mapMaybe (+1) (readMaybe s)`。它们都把“解析失败则保留失败”的分支交给映射操作：

```haskell
incrementInput "2"    -- Just 3
incrementInput "bad"  -- Nothing
```

需求若变成“解析两个整数并相加”，只有 `fmap` 还不够。选定整数类型 `Int` 后，映射加法函数只能得到：

```haskell
fmap (+) (readMaybe "2" :: Maybe Int) :: Maybe (Int -> Int)
```

`(+)` 接收两个参数；给它第一个整数后，得到的是等待第二个整数的函数。现在连这个函数也在 `Maybe` 中，不能直接应用到另一个 `Maybe Int`，这就引出了 Applicative。

### Applicative：组合多个输入计算

#### 标准接口：在上下文中应用函数

```haskell
pure  :: Applicative f => a -> f a
(<*>) :: Applicative f => f (a -> b) -> f a -> f b
```

**Applicative 解决的是：多个输入都带上下文时，如何把它们交给普通函数组合。** 它在 Functor 的基础上增加两种能力：`pure` 把普通值放入上下文；`<*>` 把上下文中的函数应用到上下文中的参数。与 `fmap` 相比，`<*>` 的左参数不再是普通函数 `a -> b`，而是 `f (a -> b)`。

输入计算的组合结构不依赖它们产出的值：可以先确定要组合哪些输入计算，再用普通函数处理结果。这不要求结果互不相关，也不意味着并行或保证所有输入都会求值。`Maybe` 可以短路；标准 `IO` 的 `<*>` 按规定的顺序组合动作，并不自动并行。具体如何求值、是否短路、如何组合效果，由实例决定。[Applicative 的原始论文](https://www.staff.city.ac.uk/~ross/papers/Applicative.html)讨论了这种受限的组合方式。

#### Maybe 实现与对照：解析两个整数，再相加

`Maybe` 的 `pure` 和 `<*>` 可以用以下专用函数说明：

```haskell
pureMaybe :: a -> Maybe a
pureMaybe x = Just x

applyMaybe :: Maybe (a -> b) -> Maybe a -> Maybe b
applyMaybe Nothing  _  = Nothing
applyMaybe (Just g) mx = mapMaybe g mx
```

函数或参数任意一侧缺失，结果就是 `Nothing`；两侧都有值，才进行普通函数应用。

沿着前面的需求，现在增加第二个输入。不使用 Applicative 接口时，要手动处理两次解析：

```haskell
sumInputsManual :: String -> String -> Maybe Int
sumInputsManual sx sy =
    case readMaybe sx of
        Nothing -> Nothing
        Just x  ->
            case readMaybe sy of
                Nothing -> Nothing
                Just y  -> Just (x + y)
```

使用 Applicative 后：

```haskell
sumInputs :: String -> String -> Maybe Int
sumInputs sx sy = (+) <$> readMaybe sx <*> readMaybe sy
```

同样的组合也可以用专用实现写成 `applyMaybe (mapMaybe (+) (readMaybe sx)) (readMaybe sy)`。`<$>` 先把加法映射到第一个解析结果，`<*>` 再接上第二个解析结果；“任何一个解析失败，整体就失败”的分支由 `Maybe` 的实例负责：

```haskell
sumInputs "2" "3"    -- Just 5
sumInputs "bad" "3"  -- Nothing
sumInputs "2" "bad"  -- Nothing
```

下面在选定整数类型 `Int` 后展示类型变化；`(+)` 本身是数值多态的，并不只适用于 `Int`：

```text
(+)                                      :: Int -> Int -> Int
(+) <$> readMaybe sx                      :: Maybe (Int -> Int)
(+) <$> readMaybe sx <*> readMaybe sy      :: Maybe Int
```

`pure (+) <*> readMaybe sx <*> readMaybe sy` 也是等价写法。关键在于：**第二个输入计算 `readMaybe sy` 不需要第一个解析的结果才能确定。** 手写版本虽然按嵌套分支组织代码，但第二步解析的输入早已是 `sy`，并不需要根据 `x` 来生成；最终的加法结果当然依赖两个值。

如果下一步要根据两数之和调用 `safeReciprocal`，情况就不同了：它不是普通的 `Int -> Double`，而是可能再次失败的 `Int -> Maybe Double`。仅做映射会引入另一层 `Maybe`，需要 Monad 来组合。

### Monad：让结果决定下一步

#### 标准接口：根据结果生成后续计算

```haskell
(>>=) :: Monad m => m a -> (a -> m b) -> m b
```

**Monad 解决的是：如何组合后一步依赖前一步结果的计算。** 它在 Applicative 的基础上增加 bind，Haskell 写作 `>>=`：接收一个带上下文的结果，以及一个 `a -> m b` 函数。实例负责处理前一步的上下文；能够继续时，将结果交给该函数，由它生成下一步计算，并把两步组合成一个 `m b`。

与 `fmap` 接收的 `a -> b` 不同，后续函数本身也返回上下文；与 Applicative 组合预先确定的输入计算不同，bind 允许根据前一步的值生成后续计算。“去掉嵌套”是这种能力的另一种描述，不是 Monad 的全部直觉；尤其不能把 `IO a` 理解成可由 bind 任意取出 `a` 的容器。关于 bind 与 `join` 的对应关系，可参见 [Control.Monad](https://downloads.haskell.org/~ghc/9.12.1/docs/libraries/base-4.21.0.0-8e62/Control-Monad.html)。

#### Maybe 实现与对照：根据两数之和安全地取倒数

`Maybe` 的 bind 可以用下面的专用函数说明：

```haskell
bindMaybe :: Maybe a -> (a -> Maybe b) -> Maybe b
bindMaybe Nothing  _ = Nothing
bindMaybe (Just x) k = k x
```

前一步失败时，后续函数不会被调用；前一步成功时，直接使用 `k x` 返回的 `Maybe`，不再额外套一层 `Just`。

继续沿用上一节的 `sumInputs`。现在要先得到两数之和，再调用前文的 `safeReciprocal`：和为零时失败，否则返回倒数。不使用 Monad 接口时，要再手动检查求和结果：

```haskell
reciprocalOfSumManual :: String -> String -> Maybe Double
reciprocalOfSumManual sx sy =
    case sumInputs sx sy of
        Nothing    -> Nothing
        Just total -> safeReciprocal total
```

使用 Monad 后：

```haskell
reciprocalOfSum :: String -> String -> Maybe Double
reciprocalOfSum sx sy = sumInputs sx sy >>= safeReciprocal
```

这里也可以写成 `bindMaybe (sumInputs sx sy) safeReciprocal`。Applicative 负责组合两个解析结果，Monad 则接着组合依赖求和结果的、可能失败的倒数计算：

```haskell
reciprocalOfSum "2" "3"    -- Just 0.2
reciprocalOfSum "2" "-2"   -- Nothing
reciprocalOfSum "bad" "3"  -- Nothing
```

第二行的解析和求和都成功，但 `safeReciprocal 0` 失败；第三行则在解析阶段失败，不会调用 `safeReciprocal`。这就是两种失败来源被组合成一个 `Maybe Double` 的效果。

对比之下，使用 `fmap` 仍然会保留外层结构：

```haskell
fmap safeReciprocal (sumInputs "2" "3")   -- Just (Just 0.2)
fmap safeReciprocal (sumInputs "2" "-2")  -- Just Nothing
```

两行的类型都是 `Maybe (Maybe Double)`。这不是 `fmap` 做错了：`safeReciprocal` 的返回类型本来就包含 `Maybe`，映射不会把内外两层失败合并。

更明确的“结果决定下一步”例子是按解析结果选键：第二步连要查什么都必须先知道 `key`，而不是组合两个预先确定的解析结果。

```haskell
lookupSelected :: String -> [(Int, String)] -> Maybe String
lookupSelected s table = readMaybe s >>= \key -> lookup key table
```

`lookupSelected "2" [(1, "one"), (2, "two")]` 得到 `Just "two"`；解析失败或键不存在都得到 `Nothing`。同一段逻辑也可以写成 `do`：

```haskell
lookupSelectedDo :: String -> [(Int, String)] -> Maybe String
lookupSelectedDo s table = do
    key <- readMaybe s
    lookup key table
```

普通的 `do` 记法是 bind 等操作的语法糖，不是另一种组合原语，也不限于 IO。

回顾这条主线：**Functor 把普通变换应用到一个解析结果；Applicative 把普通加法应用到两个解析结果；Monad 再把求和结果交给会返回新上下文的安全倒数计算。** 三者逐步增加组合能力，而不是要求把前一种写法全部换成后一种；`reciprocalOfSum` 就同时使用了 Applicative 的独立组合与 Monad 的结果依赖。

## 递进关系：强接口可以表达弱接口

### 从类型看新增的能力

把三个类型放在一起，差别就很清楚：

```haskell
fmap  :: Functor f     => (a -> b)   -> f a -> f b
(<*>) :: Applicative f => f (a -> b) -> f a -> f b
(>>=) :: Monad m       => m a -> (a -> m b) -> m b
```

`fmap` 应用普通函数；`<*>` 还能组合函数一侧的上下文；bind 则允许传入 `a -> m b`，根据前一步的值生成下一步上下文。

现代 Haskell 用超类约束直接体现这种递进。下面只摘出本文需要的核心方法，不是完整的库定义：

```haskell
class Functor f where
    fmap :: (a -> b) -> f a -> f b

class Functor f => Applicative f where
    pure  :: a -> f a
    (<*>) :: f (a -> b) -> f a -> f b

class Applicative m => Monad m where
    (>>=) :: m a -> (a -> m b) -> m b
```

也就是说，一个合法的 Monad 实例同时应当有语义一致的 Applicative 和 Functor 实例。不是名字有继承关系就够了，还要满足它们的定律与一致性要求。

### 从实现看：它们不是独立原语

有 `pure` 和 `<*>`，就能定义 `fmap`：

```haskell
mapViaApply :: Applicative f => (a -> b) -> f a -> f b
mapViaApply g mx = pure g <*> mx
```

有 `pure` 和 bind，就能定义 `<*>`，也能直接定义 `fmap`：

```haskell
applyViaBind :: Monad m => m (a -> b) -> m a -> m b
applyViaBind mf mx =
    mf >>= \g ->
    mx >>= \x ->
    pure (g x)

mapViaBind :: Monad m => (a -> b) -> m a -> m b
mapViaBind g mx = mx >>= \x -> pure (g x)
```

第一个定义在取得 `g` 后处理 `mx`，但并不根据 `g` 改变 `mx`：它只使用了 bind 能力的一部分。这正是 Applicative 的组合可以由 Monad 表达的原因。

反方向则一般不成立：

- 仅有 `fmap`，不能一般地构造 `pure` 或把两个上下文合并。
- 仅有 `pure`、`<*>`，不能一般地实现根据结果生成后续计算的 bind。

强调“一般地”，是因为对具体类型，程序可以额外使用模式匹配等能力。例如看到 `Maybe` 的构造器，我们当然可以手写 `bindMaybe`；但这不是从抽象的 Applicative 接口推导出来的。

所谓表达能力更强，指的是**组合接口允许表达更广的依赖结构**，不是说 Monad 比 Applicative 更能计算某个数学函数。对具体类型也不必强迫所有代码使用 Monad：仅需独立组合时，Applicative 已经足够，并且更直接地保留了这种结构。[标准库明确要求](https://downloads.haskell.org/~ghc/9.12.1/docs/libraries/base-4.21.0.0-8e62/Control-Applicative.html)这些操作之间满足上述推导关系；实现可以专门优化，但含义应当一致。

从另一角度看，bind 等价于先映射、再合并同种上下文：

```haskell
joinViaBind :: Monad m => m (m a) -> m a
joinViaBind mmx = mmx >>= id

bindViaJoin :: Monad m => m a -> (a -> m b) -> m b
bindViaJoin mx k = joinViaBind (fmap k mx)
```

`fmap k mx` 的类型是 `m (m b)`；`join` 将它合并为 `m b`。这里的合并只针对同一个 `m` 的两层结构，不是通用的“去掉任意包装”。

一个实际的边界例子是**累积错误的验证**。假设姓名和年龄的校验各自失败，Applicative 可以把两个错误都收集起来；但 bind 必须有前一步的成功值才能决定后一步。若前一步已经失败，根本没有这个值供后续函数使用，因而无法一般地取得后一步的错误。这样的错误累积 Applicative 不能扩展成与之语义一致的 Monad。Scala Cats 的 [Validated 文档](https://typelevel.org/cats/datatypes/validated.html)展示了这一点。不能只按接口函数的数量判断两种抽象是否等价。

### 定律保证组合不是任意行为

这些接口不仅要求类型正确，也要求组合规律成立。以下 `=` 表示语义上的等价，不是要求 Haskell 提供可执行的函数相等比较：

```text
Functor：
fmap id x = x
fmap (g . h) x = fmap g (fmap h x)

Applicative：
pure id <*> v = v
pure (.) <*> u <*> v <*> w = u <*> (v <*> w)
pure g <*> pure x = pure (g x)
u <*> pure y = pure (\g -> g y) <*> u

Monad：
pure x >>= k = k x
mx >>= pure = mx
(mx >>= k) >>= h = mx >>= (\x -> k x >>= h)
```

Functor 的定律保证恒等变换无影响、映射可组合；Applicative 的定律让提升和应用保持普通函数应用的组合规律；Monad 的定律保证 `pure` 是组合的单位、改变括号不改变含义。注意，Monad 的结合律不是允许交换步骤顺序。

再加上 `fmap g mx = pure g <*> mx` 和 `<*>` 与 bind 的一致性要求，三者才构成递进体系。Haskell 的类型检查器不会自动证明这些定律，定义实例时仍需要推理和测试。正式定律见 [Functor / Monad 文档](https://downloads.haskell.org/~ghc/9.12.1/docs/libraries/base-4.21.0.0-8e62/Control-Monad.html)与 [Applicative 文档](https://downloads.haskell.org/~ghc/9.12.1/docs/libraries/base-4.21.0.0-8e62/Control-Applicative.html)。

## 从推导回到语义：接口、实例与通用组合

前面的公式说明了三个接口之间的表达关系，但“能推导出来”还没有回答两个问题：既然操作的含义已经明确，为什么每种类型还需要自己的实现？既然具体实现不同，推导公式又为什么能通用？关键是区分三个层次：**接口规定组合能力，实例解释上下文，通用函数复用组合方式。**

### 问题一：操作的语义明确，为什么还需要具体实例？

`fmap`、`<*>`、bind 的抽象职责是明确的，但职责不等于完整实现。类型签名规定输入和输出怎样衔接，定律约束组合必须保持哪些关系；它们没有把所有上下文都规定成同一种结构、同一种行为。

例如，`fmap` 都是在应用普通函数，但对不同类型要处理不同的情况：

```haskell
fmap (+1) (Just 2)  -- Just 3
fmap (+1) Nothing   -- Nothing
fmap (+1) [2, 3]    -- [3, 4]
```

`Maybe` 的实例解释“缺失时怎么办、有值时怎么办”；列表的实例解释“怎样变换零个或多个候选”。这些具体规则不能只从抽象的 `f a` 推出来：通用代码不知道 `f` 是 `Maybe`，也不知道它是否有列表的结构。

bind 的差别更明显。对照前文的 `bindMaybe`，列表的 bind 可以用下面的专用函数说明：

```haskell
bindList :: [a] -> (a -> [b]) -> [b]
bindList xs k = concat (map k xs)
```

二者都把结果交给后续函数，但对“结果”和“继续”的解释不同：

- `Maybe`：缺失时停止；有值时调用一次后续函数。
- 列表：对每个候选调用后续函数，再把产生的候选列表连接起来。

例如，每个输入候选产生两个后续候选：

```haskell
[2, 3] >>= \x -> [x, x * 10]
-- [2, 20, 3, 30]
```

所以，“组合带上下文的计算”不是忽略上下文，而是**把上下文的具体处理交给实例，让调用者不必重复编写这些规则**。`Maybe` 和列表的标准实例可参见 [Control.Monad](https://downloads.haskell.org/~ghc/9.12.1/docs/libraries/base-4.21.0.0-8e62/Control-Monad.html)。

### 问题二：实例不同，推导 apply 和 fmap 也要按类型重写吗？

不需要。前文的 `mapViaApply`、`applyViaBind`、`mapViaBind` 都只调用接口操作，没有对 `Just`、`Nothing` 或列表构造器做模式匹配。**类型相关的规则已经由被调用的实例提供，组合这些操作的公式就可以保持不变。**

以 `applyViaBind` 为例，它的业务步骤是：函数一侧能够继续时接收 `g`，参数一侧能够继续时接收 `x`，最后用 `pure` 返回普通应用 `g x` 的结果。同一段代码在不同实例上得到不同的上下文行为：

```haskell
applyViaBind (Just (+1)) (Just 2)  -- Just 3
applyViaBind (Just (+1)) Nothing   -- Nothing
applyViaBind [(+1), (*10)] [2, 3]  -- [3, 4, 20, 30]
```

对 `Maybe`，bind 传播缺失，`pure` 构造 `Just`；对列表，bind 遍历并连接候选，`pure` 构造单元素列表。列表版本先为 `(+1)` 生成 `[3, 4]`，再为 `(*10)` 生成 `[20, 30]`，最后连接两组结果。这不是推导公式另写了一版，而是同一个公式调用了不同的具体操作。

另外两个推导也有直接的语义解释：

- `pure g <*> mx`：函数原本不带上下文，先用 `pure` 引入它，再按照实例的应用规则组合参数，得到映射。
- `mx >>= \x -> pure (g x)`：接收前一步的结果，做普通变换，再用 `pure` 返回；后续计算没有引入额外的失败或候选分支，得到映射。

这里的“接收结果”不意味着可以在上下文之外任意取值。`g`、`x` 只在 bind 的后续函数内部使用，整个表达式仍然返回带上下文的结果。

因此，**每种类型需要具体实例，不等于每个方法都必须独立手写一遍**。可以实现必要的基本操作，再用通用公式表达其他操作；也可以专门优化，但要保持语义一致。现代 Haskell 仍要求声明相应的 Functor、Applicative、Monad 实例，通用函数不会自动生成这些声明。也不能循环地用 bind 定义 apply、又用 apply 定义 bind，而不提供真正的基础实现。操作之间的一致性要求见 [Control.Applicative](https://downloads.haskell.org/~ghc/9.12.1/docs/libraries/base-4.21.0.0-8e62/Control-Applicative.html)。

### 补充角度：同样的底层结构，不一定只有一种组合语义

还可以反过来问：如果底层都是列表，组合规则是否就已经确定？并没有。普通列表的 Applicative 把列表理解为多个候选，将每个函数应用到每个参数；标准库的 `ZipList` 则包装列表，以另一种类型身份提供按位置配对的 Applicative：

```haskell
import Control.Applicative (ZipList(..))

[(+1), (*10)] <*> [2, 3]
-- [3, 4, 20, 30]

getZipList (ZipList [(+1), (*10)] <*> ZipList [2, 3])
-- [3, 30]
```

两者的映射都可以逐元素进行，但“组合两个上下文”时，一种枚举所有配对，另一种只取相同位置的配对。这说明：**上下文不只是数据存放在哪里，也包含怎样解释与组合这些数据。** 用不同类型包装同样的数据，可以明确选择不同的语义。`ZipList` 的定义与示例见 [标准库文档](https://downloads.haskell.org/~ghc/9.12.1/docs/libraries/base-4.21.0.0-8e62/Control-Applicative.html#t:ZipList)。

这也让 `pure` 的含义更准确：它不只是“套一个构造器”，而是提供与该实例组合规则相容的普通值。普通列表的 `pure x` 是 `[x]`；`ZipList` 的 `pure x` 则在每个位置都提供 `x`，可理解为 `ZipList (repeat x)`。这样 `pure g <*> xs` 才能对 `xs` 的每个位置应用 `g`，与 `fmap g xs` 一致；若只放一个元素，按位置配对就会把较长的输入截短。

因此，不能任意拼接三个接口的实例：若保留普通列表的 bind，却把 apply 改成按位置配对，`applyViaBind` 仍会枚举所有候选组合，与这个 apply 不一致。推导公式通用的前提，是它们属于**语义一致的一组实例**，而不只是类型签名恰好能对上。

### 阅读代码时：先问依赖关系，再问上下文规则

为了避免只做机械的类型推导，可以按两个维度读代码：

1. **组合能力**：是对一个结果做普通变换，组合多个预先确定的输入计算，还是根据结果生成后续计算？这分别指向 Functor、Applicative、Monad。
2. **上下文解释**：缺失如何传播，候选如何配对，动作如何组合？这由具体实例回答，不能仅凭接口名称推断。

回到 `reciprocalOfSum`：加法组合的是两个预先确定的解析计算，所以用 Applicative；安全倒数接收求和结果并返回新的可能失败计算，所以用 bind；其中任何一步失败如何影响整体，则由 `Maybe` 实例负责。

**通用推导的意义不是证明三个名字可以互换，而是把可复用的组合逻辑与类型特有的上下文处理分开。** 只需要较弱能力的代码也可以用于没有更强接口的类型；使用 bind 表达 apply，并不使 apply 获得按结果选择后续计算的能力，它只是用更强的工具实现同一个较弱的组合模式。

## 历史来源与典型应用

**概念的教学顺序，并不是历史出现的顺序。** Functor 和 Monad 来自范畴论；Applicative 作为编程接口则是在 Monad 已经用于函数式编程之后被明确提炼出来的。

- **Functor**：Eilenberg 与 Mac Lane 在 1945 年的 [《General Theory of Natural Equivalences》](https://www.ams.org/journals/tran/1945-058-00/S0002-9947-1945-0013131-6/S0002-9947-1945-0013131-6.pdf)中系统定义了范畴、函子和自然变换。数学上的函子同时映射对象与态射，并保持恒等与复合。编程中可以用“类型映射为带上下文的类型、函数映射为带上下文的函数”理解 Haskell 的接口及其两条定律；无需把完整数学形式主义当作使用 `fmap` 的前提。
- **Monad**：先有数学上的概念，再有编程中的应用；早期文献常称它为“triple”，例如 Eilenberg 与 Moore 在 1965 年的《Adjoint Functors and Triples》（早期研究背景可参见 [《Toposes, Triples and Theories》的历史介绍](https://www.tac.mta.ca/tac/reprints/articles/12/tr12.pdf)）。Moggi 将它用于计算语义；其 1991 年的 [《Notions of Computation and Monads》](https://person.dibris.unige.it/moggi-eugenio/ftp/ic91.pdf)区分值与计算，用统一结构描述多种计算效果。Wadler 随后将其推广为函数式程序的组织方式，例如 1992 年的《The Essence of Functional Programming》，用来组织异常、状态等计算；年代与论文介绍见[作者的 Monad 论文页](https://homepages.inf.ed.ac.uk/wadler/topics/monads.html)。Monad 并非为了 Haskell 的 IO 临时发明。
- **Applicative**：McBride 与 Paterson 的 [《Applicative Programming with Effects》](https://www.staff.city.ac.uk/~ross/papers/Applicative.html)发表于 2008 年，明确提出比 Monad 弱、但适用于更多类型的组合抽象；相关接口也有解析器组合的实践来源。数学上与带强度的 lax monoidal functor 对应，本文不展开这一术语。它把“不需要根据结果选择后续计算”的常见情况单独提炼出来，而不是 Monad 的简写。[Haskell 的 Applicative 文档](https://downloads.haskell.org/~ghc/9.12.1/docs/libraries/base-4.21.0.0-8e62/Control-Applicative.html)也说明了其解析器背景。

几个典型的语言应用如下。类似的操作可以采用不同名字，也不一定通过通用类型类提供：

| 语言 / 库    | 实现或应用                                                                                                                                                                                                                                                                                                                                                              |
|--------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Haskell      | 标准类型类统一表达三种能力。`Maybe` 传播缺失，列表表达多个候选，`IO` 组合动作；Applicative 风格也适用于解析器和遍历。见 [Control.Monad](https://downloads.haskell.org/~ghc/9.12.1/docs/libraries/base-4.21.0.0-8e62/Control-Monad.html)与 [Control.Applicative](https://downloads.haskell.org/~ghc/9.12.1/docs/libraries/base-4.21.0.0-8e62/Control-Applicative.html)。 |
| Scala / Cats | 标准库 `Option` 的 `map`、`flatMap` 对应这里的映射与 bind；Cats 提供通用的 Functor、Applicative、Monad 接口，并用 `Validated` 做错误累积。见 [Option](https://www.scala-lang.org/api/current/scala/Option.html)、[Cats 类型类](https://typelevel.org/cats/typeclasses.html)与 [Validated](https://typelevel.org/cats/datatypes/validated.html)。                        |
| Rust         | `Option<T>` 的 `map` 类似 `fmap`，`and_then` 类似 bind；`zip` 能组合两个已有的可选结果。它们是具体类型上的方法，而不是 Haskell 那样统一的三层类型类接口。见 [Option 官方文档](https://doc.rust-lang.org/core/option/enum.Option.html)。                                                                                                                                 |

回到本文主线：对 `Maybe`，三种接口都在处理“可能没有结果”；对 `IO`，三种接口则作用于动作。**Monad 本身不会产生副作用，也不独自保证真实 IO 的执行行为。** 理解了“根据结果组合下一步”后，就可以继续读[副作用文章]({% link _notes/fp_side_effect.md %})，了解 `IO` 的组合实现、底层操作及运行时如何一起实现这些保证。

## 附录：阅读示例所需的 Haskell 语法

本附录只覆盖本文用到的语法。语言规则可参见 Haskell 2010 报告的[表达式章节](https://www.haskell.org/onlinereport/haskell2010/haskellch3.html)及[预定义类型与类章节](https://www.haskell.org/onlinereport/haskell2010/haskellch6.html)；本文使用现代 Haskell 的 Applicative / Monad 类层级，而非照搬 2010 报告中的旧类定义。

| 语法                      | 含义与本文示例                                                                                                                                                                                                     |
|---------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `::`                      | 类型签名。`safeReciprocal :: Int -> Maybe Double` 表示输入整数，返回一个可能缺失的浮点结果。也可以在表达式后标注类型，如 `Nothing :: Maybe Int`。                                                                  |
| 小写类型变量              | `a`、`b` 可以替换为具体类型；`f`、`m` 在本文签名中是类型构造器变量，`f a` 可以是 `Maybe Int`。                                                                                                                     |
| 变量命名惯例              | `x` 常表示普通值，`mx` 表示带上下文的值或计算，`mf` 表示带上下文的函数，`mmx` 表示嵌套两层上下文。它们只是命名习惯，不是语法规定；`mx` 中的 `m` 不意味着必须使用 Monad，实际类型与约束以签名为准。使用类型变量 `f` 时，也可以对应命名为 `fx`。 |
| 函数应用                  | 写成 `g x`，不必写括号；应用结合得很紧，`Just (g x)` 中的括号用于说明 `g x` 是构造器的参数。                                                                                                                       |
| `->` 与柯里化             | 箭头右结合，`Int -> Int -> Int` 是 `Int -> (Int -> Int)`。`(+) 2` 返回一个等第二个整数的函数；函数应用左结合，`g x y` 是 `(g x) y`。                                                                               |
| 运算符                    | `(+)`、`(<*>)`、`(>>=)` 将中缀运算符作为函数引用；`(+1)` 是运算符截面，等价于 `\x -> x + 1`。`<$>` 与 `<*>` 同优先级且左结合，所以 `g <$> mx <*> my` 是 `(g <$> mx) <*> my`。                                      |
| `\x -> expression`        | 匿名函数（lambda）。`\key -> lookup key table` 接收 `key`，返回查找结果。                                                                                                                                          |
| `data` 与构造器           | 开头的 `data Maybe a` 声明定义两种情况，竖线分隔选择。`Just`、`Nothing` 既用于构造值，也用于模式匹配。本文只用该声明解释标准类型。                                                                                 |
| 模式匹配                  | `mapMaybe g Nothing = ...` 匹配缺失；`mapMaybe g (Just x) = ...` 匹配有值并命名为 `x`；`_` 匹配但不绑定名称。多个定义方程按顺序尝试。                                                                              |
| `class`、`instance`、`=>` | `class` 定义一组操作，`instance` 为具体类型实现它们。`Functor f => ...` 要求 `f` 有 Functor 实例；类声明中的 `class Functor f => Applicative f` 则声明超类约束。这里不是面向对象的对象继承。                       |
| `id` 与 `.`               | `id x = x`；`.` 是函数复合，`(g . h) x = g (h x)`。定律中的 `pure (.)` 把复合函数放入上下文。                                                                                                                      |
| `do` 与 `<-`              | 本文的 `do { key <- readMaybe s; lookup key table }` 对应 `readMaybe s >>= \key -> lookup key table`。`<-` 不是可变赋值；在 `Maybe` 中，前一步失败便不会进入后续分支。缩进确定语句块，最后一行是整个块返回的计算。 |
| `pure` 与 `return`        | 都把普通值放入相应上下文，合法 Monad 实例中两者应一致。Haskell 的 `return` 不会提前退出函数；本文统一使用 `pure`。                                                                                                 |
| `import`、列表与字符串    | `import Text.Read (readMaybe)` 导入指定函数；`[(1, "one")]` 是包含一个二元组的列表，`String` 是字符列表的类型别名。                                                                                                |

本文业务示例中的 `readMaybe` 来自 [Text.Read](https://downloads.haskell.org/~ghc/9.12.1/docs/libraries/base-4.21.0.0-8e62/Text-Read.html)，解析失败时返回 `Nothing`；`lookup` 查找关联列表中的键，找不到时也返回 `Nothing`。`fromIntegral` 在倒数示例中把 `Int` 转为所需的数值类型。

在 GHCi 中，先执行 `import Text.Read (readMaybe)`，再输入表达式或函数定义即可实验；多行定义可以放在 `:{` 和 `:}` 之间。若保存为 `.hs` 文件，`import` 必须放在顶层定义之前。文中的标准类型/类摘录仅作解释，不要连同它们一起重新定义标准库。
