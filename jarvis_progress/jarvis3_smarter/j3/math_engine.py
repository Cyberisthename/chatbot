"""Safe local AST -> SymPy arithmetic/algebra. Never eval()/parse_expr on user strings."""
import ast,re
import sympy as s
FUN={'sin':s.sin,'cos':s.cos,'tan':s.tan,'sqrt':s.sqrt,'log':s.log,'exp':s.exp}
def expr(text):
 if len(text)>160:raise ValueError('expression too long')
 tree=ast.parse(text.strip().replace('^','**'),mode='eval')
 if sum(1 for _ in ast.walk(tree))>65:raise ValueError('too complex')
 def conv(n):
  if isinstance(n,ast.Expression):return conv(n.body)
  if isinstance(n,ast.Constant) and type(n.value) in [int,float] and abs(n.value)<10**12:return s.Rational(str(n.value))
  if isinstance(n,ast.Name) and re.fullmatch('[a-z]',n.id):return s.Symbol(n.id)
  if isinstance(n,ast.Name) and n.id in ['pi','e']:return s.pi if n.id=='pi' else s.E
  if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):return conv(n.operand)*(-1 if isinstance(n.op,ast.USub) else 1)
  if isinstance(n,ast.BinOp):
   a,b=conv(n.left),conv(n.right)
   if isinstance(n.op,ast.Add):return a+b
   if isinstance(n.op,ast.Sub):return a-b
   if isinstance(n.op,ast.Mult):return a*b
   if isinstance(n.op,ast.Div):return a/b
   if isinstance(n.op,ast.Pow) and b.is_number and abs(b)<=20:return a**b
  if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in FUN and len(n.args)==1 and not n.keywords:return FUN[n.func.id](conv(n.args[0]))
  raise ValueError('unsupported syntax')
 return conv(tree)
def answer(text):
 t=text.strip().rstrip('?.!');t=re.sub(r'^(?:please )?(?:what is|what\'s|calculate|compute|evaluate)\s+','',t,flags=re.I)
 try:
  m=re.match(r'^(?:solve)\s+(.+?)(?:\s+for ([a-z]))?$',t,re.I)
  if m and '='in m[1]:
   a,b=m[1].split('=',1);x=s.Symbol(m[2] or 'x');eq=expr(a)-expr(b)
   if not eq.is_polynomial(x) or s.degree(eq,x)>4:return None
   sol=s.solve(eq,x);return f'{x} = '+', '.join(map(str,sol))
  m=re.match(r'^(differentiate|derivative of|integrate|integral of)\s+(.+?)(?:\s+(?:with respect to|wrt) ([a-z]))?$',t,re.I)
  if m:
   e=expr(m[2]);x=s.Symbol(m[3] or 'x')
   if not e.is_polynomial(x) or s.degree(e,x)>10:return None
   return str(s.diff(e,x)) if m[1].lower() in ['differentiate','derivative of'] else str(s.integrate(e,x))+' + C'
  if re.fullmatch(r'[\d\s+*/().^%-]+',t) and re.search(r'\d',t):return str(expr(t))
 except (ValueError,SyntaxError,TypeError,ZeroDivisionError,OverflowError):return None
 return None
