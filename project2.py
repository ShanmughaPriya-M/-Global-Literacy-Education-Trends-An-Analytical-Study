import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sqlalchemy import create_engine
user = "root"
password = "root"
host = "127.0.0.1"
port = "3306"
database = "global_literacy"
connection_string = f"mysql+mysqlconnector://{user}:{password}@{host}:{port}/{database}"
engine = create_engine(connection_string)

'''----Data Collection---'''
df_adult=pd.read_csv("adult_data.csv",index_col=0)
df_youth=pd.read_csv("youth_data.csv",index_col=0)
df_illiterate=pd.read_csv("illiterate_data.csv",index_col=0)
df_gdp=pd.read_csv("gdp_data.csv",index_col=0)
df_avg=pd.read_csv("avg_data.csv",index_col=0)
'''----To Standardize country names----'''
non_countries=['Central and Southern Asia (SDG)','East Asia and Pacific (WB)','Eastern and South-Eastern Asia (SDG)','Europe and Central Asia (WB)','Europe and Northern America (SDG)','Latin America and Caribbean (WB)','Latin America and the Caribbean (SDG)','Low-income countries','Lower-middle-income countries','Middle East and North Africa (WB)','Middle-income countries','North America (WB)','Northern Africa and Western Asia (SDG)','Oceania (excluding Australia and New Zealand) (SDG)','South Asia (WB)','Sub-Saharan Africa (SDG)','Upper-middle-income countries','High-income countries','Sub-Saharan Africa (WB)','Western Europe (Buringh and van Zanden)','World']

'''---Literacy-Data Merging---'''
df_literacy=pd.merge(df_adult,df_youth,on=['entity','year','code'],how='inner')

"""---Literacy-Data Cleaning---"""
df_literacy=df_literacy[(df_literacy['year']>=1990) & (df_literacy['year']<=2023)] #year filter
df_literacy = df_literacy.rename(columns={
    'adult_literacy_rate__population_15plus_years__both_sexes__pct__lr_ag15t99': 'adult_literacy_rate',
    'youth_literacy_rate__population_15_24_years__male__pct__lr_ag15t24_m': 'youth_literacy_rate_m',
    'youth_literacy_rate__population_15_24_years__female__pct__lr_ag15t24_f': 'youth_literacy_rate_f'
}) #column name shortening
df_literacy=df_literacy[~df_literacy['entity'].isin(non_countries)] #standardize country names alone
print(df_literacy.info()) #structure of data
print(df_literacy.shape) #shape of data
df_literacy=df_literacy.drop_duplicates() #remove duplicates
print(df_literacy.describe()) #info about the data to handle missing values
print(df_literacy.isnull().sum()) #number of missing values
df_literacy.to_csv("literacy.csv")

"""---Illiterate-Data Cleaning---"""
df_illiterate=df_illiterate[(df_illiterate['year']>=1990) & (df_illiterate['year']<=2023)] #year filter
df_illiterate=df_illiterate[~df_illiterate['entity'].isin(non_countries)] #standardize country names alone
df_illiterate.to_csv("illiterate_data.csv")

'''---Gdp Scooling-Data Merging---'''
df_gdp_schooling=pd.merge(df_gdp,df_avg,on=['entity','year','code','owid_region'],how='inner')

"""---Gdp Scooling-Data Cleaning---"""
df_gdp_schooling=df_gdp_schooling[(df_gdp_schooling['year']>=1990) & (df_gdp_schooling['year']<=2023)] #year filter
df_gdp_schooling=df_gdp_schooling.rename(columns={
    'mf_youth_and_adults__15_64_years__average_years_of_education':'avg_educationyears',
    'ny_gdp_pcap_pp_kd':'gdp_pcap'
}) #column name shortening
print(df_gdp_schooling.info()) #structure of data
print(df_gdp_schooling.shape) #shape of data
df_gdp_schooling=df_gdp_schooling.drop_duplicates() #remove duplicates
print(df_gdp_schooling.describe()) #info about the data to handle missing values
print(df_gdp_schooling.isnull().sum()) #number of missing values
skew_value1 = df_gdp_schooling['literacy_rate'].skew() #skew value calculation for imputing missing values
print(f"Skewness_LR: {skew_value1}") 
skew_value2 = df_gdp_schooling['avg_educationyears'].skew() #skew value calculation for imputing missing values
print(f"Skewness_avg: {skew_value2}")
median_literacy_Rate=df_gdp_schooling['literacy_rate'].median() 
mean_avg_educationyears=df_gdp_schooling['avg_educationyears'].mean() 
df_gdp_schooling['literacy_rate']=df_gdp_schooling['literacy_rate'].fillna(median_literacy_Rate) #median value filled for null since skew value is between -1.5 and -1
df_gdp_schooling['avg_educationyears']=df_gdp_schooling['avg_educationyears'].fillna(mean_avg_educationyears) #mean value filled for null since skew value is between -0.5 and 0
df_gdp_schooling=df_gdp_schooling[~df_gdp_schooling['entity'].isin(non_countries)] #standardize country names alone
df_gdp_schooling.to_csv("gdp_schooling.csv")
    

'''---Feature Engineering---'''
df_m1=pd.merge(df_gdp_schooling,df_illiterate,on=['entity','code','year','literacy_rate'])
df_m1['literate_people']=df_m1['literacy_rate']*df_m1['population_historical'] #literate people population
df_m1['illiterate_people']=df_m1['illiteracy_rate']*df_m1['population_historical'] #illiterate people population
df_gdp_1=df_gdp_schooling.copy()
df_literacy_1=df_literacy.copy()
df_gdp_1['GDP per Schooling Year']=(df_gdp_1['gdp_pcap']*df_gdp_1['population_historical'])/df_gdp_1['avg_educationyears'] #GDP per Schooling Year
df_gdp_1['Education_Index']=df_gdp_1['literacy_rate']/df_gdp_1['avg_educationyears'] #Education_Index
df_literacy_1['youth_gender_gaprate']=df_literacy_1['youth_literacy_rate_m']-df_literacy_1['youth_literacy_rate_f'] #youth_gender_gaprate
df_literacy_1['Youth Literacy Rate Average']=(df_literacy_1['youth_literacy_rate_f']+df_literacy_1['youth_literacy_rate_m'])/2 #Youth Literacy Rate Average
df_m2=pd.merge(df_literacy_1,df_gdp_schooling,on=['entity','year','code'])
df_m2['adult_literacy_population']=(df_m2['adult_literacy_rate']/100)*df_gdp_schooling['population_historical'] #adult_literacy_population
df_m2['youth_literacy_population']=(df_m2['Youth Literacy Rate Average']/100)*df_gdp_schooling['population_historical'] #youth_literacy_population
df_m2=df_m2.sort_values(by=['entity','year'])
df_m2['Literacy Growth Rate']=df_m2.groupby('entity')['literacy_rate'].pct_change()*100 #Literacy Growth Rate
df_m2['Literacy Growth Rate'].fillna(0) #Literacy Growth Rate-Data Cleaning
df_m2.to_csv("sample2.csv")
df_gdp_1.to_csv("gdp_schooling_1.csv")
df_literacy_1.to_csv("literacy_1.csv")


'''----python-mysql connnection'''
with engine.begin() as connection:
    df_literacy.to_sql('literacy_rates', con=connection, if_exists='replace', index=False) #table creation
    df_illiterate.to_sql('illiteracy_population', con=connection, if_exists='replace', index=False)
    df_gdp_schooling.to_sql('gdp_schooling', con=connection, if_exists='replace', index=False)

'''-----plotting-----'''
#Literacy rate across countries
sns.histplot(df_illiterate['literacy_rate'], bins=20, kde=True, color='skyblue')
plt.title('Distribution of Literacy Rate (%)')
plt.xlabel('Literacy Rate')
plt.ylabel('Number of Countries')
plt.show()

#GDP per capita distribution
sns.boxplot(x=df_gdp_schooling['gdp_pcap'], color='lightgreen')
plt.title('Box Plot of GDP per Capita')
plt.xlabel('GDP per Capita ($)')
plt.show()

#GDPvsLiteracyrate
sns.scatterplot(x=df_illiterate['literacy_rate'],y=df_gdp_schooling['gdp_pcap'])
plt.title('Scatter Plot of GDP vs Literacy Rate')
plt.xlabel('literacy Rate')
plt.ylabel('GDP')
plt.show()

#yearvsliteracyrate
sns.lineplot(x=df_illiterate['year'],y=df_illiterate['literacy_rate'])
plt.title('Line Plot of year vs Literacy Rate')
plt.xlabel('year')
plt.ylabel('literacy rate')
plt.show()

'''----sql----'''
with engine.begin() as connection:
    queries = {
    "top 5 countries with highest adult literacy in 2020":"select entity,adult_literacy_rate from literacy_rates where year=2020 order by adult_literacy_rate desc limit 5",
    "countries where female youth literacy < 80%":"select entity,youth_literacy_rate_f from literacy_rates where youth_literacy_rate_f<80 and year=2020",
    "Average adult literacy per continent (owid region)":"select owid_region,avg(adult_literacy_rate) as average_adult_literacy from literacy_rates group by owid_region",
    "Countries with illiteracy % > 20% in 2000":"select entity,illiteracy_rate from illiteracy_population where illiteracy_rate<20 and year=2000",
    "Trend of illiteracy % for India (2000 to 2020)":"select entity,year,illiteracy_rate from illiteracy_population where entity='India' and year between 2000 and 2020",
    "Top 10 countries with largest illiterate population in the last year":"select entity,illiteracy_rate from illiteracy_population where year=2023 order by illiteracy_rate desc limit 10",
    "countries with avg_years_schooling > 7 and gdp_per_capita < 5000":"select entity,year,avg_educationyears,gdp_pcap from gdp_schooling where avg_educationyears>7 and gdp_pcap<5000 and year=2020",
    "Rank countries by GDP per schooling for the year 2020":"select entity,(gdp_pcap/avg_educationyears) as gdp_per_schooling from gdp_schooling where year=2020",
    "global average schooling years per year":"select year,avg(avg_educationyears) as global_average_schooling_years from gdp_schooling group by year order by year",
    "top 10 countries in 2020 with highest GDP per capita but lowest average years of schooling(less than 6)":"select entity,gdp_pcap,avg_educationyears from gdp_schooling where avg_educationyears>6 and year=2020 order by gdp_pcap desc limit 10",
    "countries where the illiterate population is high despite having more than 10 average years of schooling":"select i.entity,i.illiteracy_rate,g.avg_educationyears from illiteracy_population i join gdp_schooling g  on i.entity=g.entity and i.year=g.year where g.avg_educationyears>10 order by i.illiteracy_rate desc limit 10",
    "literacy rates and GDP per capita growth for India over the last 20 years":"select l.year,l.adult_literacy_rate,l.youth_literacy_rate_m,l.youth_literacy_rate_f,g.gdp_pcap from literacy_rates l join gdp_schooling g on l.entity=g.entity and l.year=g.year where l.entity='India' and l.year between 2003 and 2023",
    "difference between youth literacy male and female rates for countries with GDP per capita above $30,000 in 2020":"select g.entity,g.gdp_pcap,l.youth_literacy_rate_m,l.youth_literacy_rate_f,abs(l.youth_literacy_rate_m-l.youth_literacy_rate_f) as diff from gdp_schooling g join literacy_rates l on l.entity=g.entity and l.year=g.year where g.gdp_pcap>30000 and l.year=2020 order by g.gdp_pcap desc"}
    for title,sql in queries.items():
        print(f"\n--- {title} ---")
        print(pd.read_sql_query(sql, con=connection))


