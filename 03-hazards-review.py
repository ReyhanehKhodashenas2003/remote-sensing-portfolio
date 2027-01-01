import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
import seaborn as sns
import plotly.express as px
from matplotlib.patches import Patch

# %%
# Load Data
file_path = "Article Review Final Edition.xlsx"
df = pd.read_excel(file_path, header=2)
df = df.loc[:, ~df.columns.astype(str).str.contains('^Unnamed')]

# %%
# Chart 1 : Donut Chart
disaster_primary = df['Disaster'].astype(str).str.split(r'[&,]').str[0].str.strip()
disaster_primary = disaster_primary[~disaster_primary.isin(['-', 'nan', 'Natural Disaster', 'Natural Disasters'])]
counts = disaster_primary.value_counts()
counts = counts[counts > 0]

# Define Better Colors
colors = ['#4B7BB6', '#FF8C42', '#6A9C89', '#C94F4F', '#4A6FA5', '#E9B35F', '#7B6C8C', '#5C9E7E']

fig, ax = plt.subplots(figsize=(10, 8))

# Donut Chart
wedges, texts, autotexts = ax.pie(counts.values, 
                                   labels=None,
                                   autopct=lambda pct: f'{pct:.1f}%' if pct > 3 else '',
                                   colors=colors[:len(counts)],
                                   wedgeprops=dict(width=0.5, edgecolor='white', linewidth=2),
                                   pctdistance=0.75,
                                   startangle=90)

# Clean Percentage Texts
for autotext in autotexts:
    autotext.set_fontsize(10)
    autotext.set_fontweight('bold')
    autotext.set_color('white')

# Add Center Circle
centre_circle = plt.Circle((0, 0), 0.3, fc='white', linewidth=2, edgecolor='white')
ax.add_artist(centre_circle)

# External Legend
ax.legend(wedges, counts.index, 
          title="Disaster Types", 
          loc="center left", 
          bbox_to_anchor=(1, 0, 0.5, 1),
          frameon=True,
          fancybox=True,
          shadow=True)

plt.title('Distribution of Primary Disaster Types', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig("Chart1.png", dpi=300, bbox_inches='tight')
plt.show()

# %%
# Chart 2 : Heatmap - Disaster & Learning Approach Correlation

df_heat = df.copy()

# Extract first disaster if multiple exist
df_heat['Primary_Disaster'] = df_heat['Disaster'].astype(str).str.split(r'[&,]').str[0].str.strip()
df_heat = df_heat[~df_heat['Primary_Disaster'].isin(['-', 'nan', 'Natural Disaster'])]

# Improved classification
def simplify_ml(col):
    if pd.isna(col) or col == '-':
        return 'None'
    
    col_str = str(col).lower()
    
    has_dl = 'deep' in col_str
    has_ml = 'machine' in col_str
    
    if has_dl and has_ml:
        return 'Both'
    elif has_dl:
        return 'Deep Learning'
    elif has_ml:
        return 'Machine Learning'
    else:
        return 'Other'

df_heat['ML_Simple'] = df_heat['Deep Learning | Machine Learning'].apply(simplify_ml)

# Create contingency matrix
cross_tab = pd.crosstab(df_heat['Primary_Disaster'], df_heat['ML_Simple'])

plt.figure(figsize=(10,7))
sns.heatmap(
    cross_tab,
    annot=True,
    fmt='d',
    cmap='YlOrRd',
    linewidths=0.5,
    cbar_kws={'label': 'Number of Studies'}
)

plt.title('Disaster Type vs Learning Approach', fontsize=14, fontweight='bold')
plt.xlabel('Learning Approach', fontsize=12)
plt.ylabel('Primary Disaster Type', fontsize=12)

plt.xticks(rotation=0)
plt.yticks(rotation=0)

plt.tight_layout()
plt.savefig("Chart2.png", dpi=300, bbox_inches='tight')
plt.show()

# %%
# Chart 3 : Bar Chart - Number of Articles Per Year (2009 to 2025)
df['Year'] = pd.to_numeric(df['Year'], errors='coerce')

# Set Fixed Range from 2009 to 2025
START_YEAR = 2009
END_YEAR = 2025
all_years = range(START_YEAR, END_YEAR + 1)

# Calculate Number of Articles Per Year
year_counts = df['Year'].dropna().astype(int).value_counts().sort_index()
full_counts = [year_counts.get(year, 0) for year in all_years]

plt.figure(figsize=(16, 6))

colors_bar = plt.cm.Blues(np.linspace(0.3, 0.9, len(all_years)))
bars = plt.bar(all_years, full_counts, color=colors_bar, edgecolor='navy', linewidth=1.2, alpha=0.85)

# Add Numbers on Top of Each Bar
for bar, count in zip(bars, full_counts):
    if count > 0:
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                 str(int(count)), ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.title('Number of Articles Published Per Year (2009-2025)', fontsize=16, fontweight='bold', pad=15)
plt.xlabel('Year', fontsize=12)
plt.ylabel('Number of Articles', fontsize=12)
plt.xticks(all_years, rotation=45, ha='right')
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.gca().set_axisbelow(True)
plt.ylim(0, max(full_counts) + 3)

plt.tight_layout()
plt.savefig("Chart3.png", dpi=300, bbox_inches='tight')
plt.show()

# %%
# Chart 4 : Line Chart - Growth Trend of Learning Approaches (2009 to 2025)
df_ml_line = df[df['Year'].notna()].copy()
df_ml_line['Year'] = df_ml_line['Year'].astype(int)
df_ml_line['ML_Category'] = df_ml_line['Deep Learning | Machine Learning'].apply(simplify_ml)
df_ml_line = df_ml_line[df_ml_line['Year'] >= START_YEAR]
df_ml_line = df_ml_line[~df_ml_line['ML_Category'].isin(['None', 'Both/Other'])]

# Calculate Counts Per Year for Each Method
ml_trend = pd.crosstab(df_ml_line['Year'], df_ml_line['ML_Category'])
ml_trend = ml_trend.reindex(all_years, fill_value=0)

plt.figure(figsize=(16, 6))

# Plot Lines With Markers
plt.plot(ml_trend.index, ml_trend['Machine Learning'], 
         marker='o', linewidth=2.5, markersize=8, 
         color='#FF8C42', label='Machine Learning', 
         markerfacecolor='white', markeredgewidth=2)

plt.plot(ml_trend.index, ml_trend['Deep Learning'], 
         marker='s', linewidth=2.5, markersize=8, 
         color='#4B7BB6', label='Deep Learning',
         markerfacecolor='white', markeredgewidth=2)

# Fill Under The Curves
plt.fill_between(ml_trend.index, ml_trend['Machine Learning'], 0, alpha=0.1, color='#FF8C42')
plt.fill_between(ml_trend.index, ml_trend['Deep Learning'], 0, alpha=0.1, color='#4B7BB6')

plt.title('Growth Trend of Machine Learning & Deep Learning (2009-2025)', 
          fontsize=16, fontweight='bold', pad=15)
plt.xlabel('Year', fontsize=12)
plt.ylabel('Number of Articles', fontsize=12)
plt.legend(loc='upper left', frameon=True, fancybox=True, shadow=True)
plt.grid(True, linestyle='--', alpha=0.6)
plt.xticks(all_years[::2], rotation=45, ha='right')
plt.xlim(START_YEAR - 0.5, END_YEAR + 0.5)
plt.ylim(0, max(ml_trend.max()) + 3)

# Add Labels on Points
for year in all_years:
    ml_count = ml_trend.loc[year, 'Machine Learning'] if year in ml_trend.index else 0
    dl_count = ml_trend.loc[year, 'Deep Learning'] if year in ml_trend.index else 0
    if ml_count > 0:
        plt.annotate(str(ml_count), (year, ml_count), textcoords="offset points", 
                    xytext=(0, 12), ha='center', fontsize=8, color='#FF8C42', fontweight='bold')
    if dl_count > 0:
        plt.annotate(str(dl_count), (year, dl_count), textcoords="offset points", 
                    xytext=(0, 12), ha='center', fontsize=8, color='#4B7BB6', fontweight='bold')

plt.tight_layout()
plt.savefig("Chart4.png", dpi=300, bbox_inches='tight')
plt.show()

# %%
# Chart 5 : Stacked Bar Chart - Disaster Types Over Time (2009 to 2025)
df_time = df[df['Year'].notna()].copy()
df_time['Year'] = df_time['Year'].astype(int)
df_stacked = df_time[df_time['Year'] >= START_YEAR].copy()
df_stacked['Primary_Disaster'] = df_stacked['Disaster'].astype(str).str.split(r'[&,]').str[0].str.strip()
df_stacked = df_stacked[~df_stacked['Primary_Disaster'].isin(['-', 'nan', 'Natural Disaster'])]

# Yearly Grouping With All Years
disaster_by_year = pd.crosstab(df_stacked['Year'], df_stacked['Primary_Disaster'])
disaster_by_year = disaster_by_year.reindex(all_years, fill_value=0)

# Remove Columns That Are All Zeros
disaster_by_year = disaster_by_year.loc[:, (disaster_by_year != 0).any(axis=0)]

plt.figure(figsize=(16, 7))
disaster_by_year.plot(kind='bar', stacked=True, colormap='tab20', edgecolor='white', linewidth=0.5, ax=plt.gca())
plt.title('Stacked Distribution of Disaster Types Over Time (2009-2025)', fontsize=14, fontweight='bold')
plt.xlabel('Year', fontsize=12)
plt.ylabel('Number of Studies', fontsize=12)
plt.legend(title='Disaster Type', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("Chart5.png", dpi=300, bbox_inches='tight')
plt.show()

# %%
import pandas as pd
import matplotlib.pyplot as plt

# Excel File Path
file_path = "Article Review Final Edition.xlsx"

# Read Excel File
# Headers are located in row 3, so header=2
df = pd.read_excel(
    file_path,
    sheet_name="Sheet1",
    header=2
)

# Remove completely empty rows
df = df.dropna(how="all")

# -----------------------------
# Chart 6: Pie Chart - DEM Usage
# -----------------------------

if 'DEM' in df.columns:

    # Clean DEM column
    df['DEM_Usage'] = df['DEM'].astype(str).str.strip()

    # Categorize DEM Usage
    df['DEM_Usage'] = df['DEM_Usage'].apply(
        lambda x: 'With DEM'
        if x == '+'
        else (
            'Without DEM'
            if x == '-'
            else 'Not Specified'
        )
    )

    # Count DEM Usage
    dem_counts = df['DEM_Usage'].value_counts()

    # Remove categories with zero count
    dem_counts = dem_counts[dem_counts > 0]

    # Define colors manually based on category
    color_map = {
        'With DEM': '#4B7BB6',
        'Without DEM': '#FF8C42',
        'Not Specified': '#C94F4F'
    }

    colors_pie = [
        color_map[category]
        for category in dem_counts.index
    ]

    # Slight separation between pie slices
    explode = [0.05] * len(dem_counts)

    # Create Figure
    plt.figure(figsize=(8, 8))

    wedges, texts, autotexts = plt.pie(
        dem_counts.values,
        labels=dem_counts.index,
        autopct='%1.1f%%',
        colors=colors_pie,
        explode=explode,
        shadow=True,
        startangle=90,
        counterclock=False
    )

    # Format labels
    for text in texts:
        text.set_fontsize(11)
        text.set_fontweight('bold')

    # Format percentage labels
    for autotext in autotexts:
        autotext.set_fontsize(10)
        autotext.set_fontweight('bold')
        autotext.set_color('white')

    # Total number of articles
    total = dem_counts.sum()

    # Chart Title
    plt.title(
        f'DEM Usage in Studies\n(Total: {total} articles)',
        fontsize=14,
        fontweight='bold',
        pad=20
    )

    plt.axis('equal')
    plt.tight_layout()

    # Save Chart
    output_path = "Chart6.png"

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches='tight'
    )

    plt.show()

    # Print Results
    print("\nDEM Usage Summary:")
    print(dem_counts)

    print(f"\nTotal Articles: {total}")
    print(f"\nChart saved at:\n{output_path}")

else:
    print("Error: 'DEM' column was not found in the Excel file.")

# %%
# Chart 7 : World Map - Regions of Interest
rois = df['ROI'].dropna().astype(str)
all_rois = [item.strip() for sublist in rois.str.split(',') for item in sublist if item.strip()]

country_counts = pd.Series(all_rois).value_counts().reset_index()
country_counts.columns = ['country', 'studies']

iso3_map = {
    'USA': 'USA', 'US': 'USA', 'United States': 'USA', 'America': 'USA',
    'Canada': 'CAN', 'Mexico': 'MEX',
    'UK': 'GBR', 'United Kingdom': 'GBR', 'England': 'GBR',
    'Germany': 'DEU', 'France': 'FRA', 'Italy': 'ITA', 'Spain': 'ESP',
    'Netherlands': 'NLD', 'Switzerland': 'CHE', 'Sweden': 'SWE',
    'Norway': 'NOR', 'Denmark': 'DNK', 'Finland': 'FIN',
    'Poland': 'POL', 'Russia': 'RUS', 'Turkey': 'TUR',
    'Greece': 'GRC', 'Portugal': 'PRT', 'Ireland': 'IRL',
    'Belgium': 'BEL', 'Austria': 'AUT', 'Czech Republic': 'CZE',
    'China': 'CHN', 'India': 'IND', 'Japan': 'JPN', 'South Korea': 'KOR',
    'Iran': 'IRN', 'Indonesia': 'IDN', 'Vietnam': 'VNM', 'Thailand': 'THA',
    'Malaysia': 'MYS', 'Singapore': 'SGP', 'Pakistan': 'PAK',
    'Bangladesh': 'BGD', 'Nepal': 'NPL', 'Sri Lanka': 'LKA',
    'Saudi Arabia': 'SAU', 'Israel': 'ISR', 'UAE': 'ARE',
    'Tanzania': 'TZA', 'Kenya': 'KEN', 'Nigeria': 'NGA', 'South Africa': 'ZAF',
    'Egypt': 'EGY', 'Morocco': 'MAR', 'Ghana': 'GHA', 'Ethiopia': 'ETH',
    'Uganda': 'UGA', 'Rwanda': 'RWA', 'Cameroon': 'CMR',
    'Brazil': 'BRA', 'Argentina': 'ARG', 'Colombia': 'COL', 'Chile': 'CHL',
    'Peru': 'PER', 'Venezuela': 'VEN', 'Ecuador': 'ECU',
    'Australia': 'AUS', 'New Zealand': 'NZL',
}

def get_iso3(country_name):
    if country_name in iso3_map:
        return iso3_map[country_name]
    for key in iso3_map:
        if country_name.lower() == key.lower():
            return iso3_map[key]
    return None

country_counts['iso3'] = country_counts['country'].apply(get_iso3)
unmapped = country_counts[country_counts['iso3'].isna()]
mapped = country_counts.dropna(subset=['iso3']).copy()

if len(mapped) > 0:
    fig = px.choropleth(
        mapped,
        locations='iso3',
        color='studies',
        hover_name='country',
        color_continuous_scale='Viridis',
        title=f'Number of Studies by Country/Region<br><sup>Total mapped countries: {len(mapped)} | Total studies: {mapped["studies"].sum()}</sup>',
        labels={'studies': 'Number of Studies'},
        projection='natural earth'
    )
    
    fig.update_layout(
        title_x=0.5,
        title_font_size=16,
        geo=dict(
            showframe=False,
            showcoastlines=True,
            coastlinecolor='gray',
            showland=True,
            landcolor='lightgray',
            showocean=True,
            oceancolor='lightblue',
            showcountries=True,
            countrycolor='white'
        ),
        margin={"r":0, "t":50, "l":0, "b":0}
    )
    
    fig.show()
    fig.write_html("Chart7.html")
    
    mapped.to_csv('mapped_countries.csv', index=False)
    if len(unmapped) > 0:
        unmapped.to_csv('unmapped_regions.csv', index=False)

# %%
# Chart 8 : Cumulative Growth of Articles (2009 - 2025)
cumulative_counts = np.cumsum(full_counts)

plt.figure(figsize=(14, 7))

# Area Fill With Gradient Effect
plt.fill_between(all_years, cumulative_counts, alpha=0.3, color='steelblue', label='Cumulative Growth')
plt.plot(all_years, cumulative_counts, marker='o', color='darkblue', linewidth=2.5, markersize=8,
         markerfacecolor='white', markeredgewidth=2, markeredgecolor='darkblue')

# Add Numbers on Points
for year, cum in zip(all_years, cumulative_counts):
    if cum > 0:
        plt.annotate(str(int(cum)), (year, cum), textcoords="offset points", 
                    xytext=(0, 12), ha='center', fontsize=8, fontweight='bold', color='darkblue')

plt.title('Cumulative Growth of Publications in Disaster Remote Sensing (2009-2025)', 
          fontsize=15, fontweight='bold', pad=20)
plt.xlabel('Year', fontsize=12)
plt.ylabel('Cumulative Number of Articles', fontsize=12)
plt.legend(loc='upper left', frameon=True, fancybox=True, shadow=True)
plt.grid(True, linestyle='--', alpha=0.6)
plt.xticks(all_years[::2], rotation=45, ha='right')
plt.xlim(START_YEAR - 0.5, END_YEAR + 0.5)
plt.ylim(0, max(cumulative_counts) + 10)

plt.tight_layout()
plt.savefig("Chart8.png", dpi=300, bbox_inches='tight')
plt.show()

# %%
# Chart 9 : Stacked Bar Chart
fig, ax = plt.subplots(figsize=(16, 7))

# Plot Stacked Bars
disaster_year_stacked = disaster_by_year.T
disaster_year_stacked.plot(kind='bar', stacked=True, ax=ax, 
                           colormap='tab20', edgecolor='white', linewidth=0.5)

ax.set_xlabel('Disaster Type', fontsize=12, fontweight='bold')
ax.set_ylabel('Number of Studies', fontsize=12, fontweight='bold')
ax.set_title('Stacked Bar Chart: Disaster Distribution Across Years (2009-2025)', 
             fontsize=15, fontweight='bold', pad=20)
ax.legend(title='Year', bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)

plt.xticks(rotation=45, ha='right')

plt.tight_layout()
plt.savefig("Chart9.png", dpi=300, bbox_inches='tight')
plt.show()

# %%
# Chart 10 : All Satellite Sensors
plt.figure(figsize=(20, 12))

all_satellites = []
for sat in df['Satellites'].dropna():
    items = [s.strip() for s in str(sat).split(',') if s.strip() and s.strip() != '-' and s.strip().lower() != 'no data']
    all_satellites.extend(items)

sat_counts_all = pd.Series(all_satellites).value_counts()
total_unique_sensors = len(sat_counts_all)
total_mentions = sat_counts_all.sum()

bars = plt.bar(range(len(sat_counts_all)), sat_counts_all.values, 
               color='steelblue', alpha=0.7, edgecolor='gray', linewidth=0.5)

for i, (bar, count) in enumerate(zip(bars, sat_counts_all.values)):
    if count > 0:
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                str(int(count)), ha='center', va='bottom', 
                fontsize=6, rotation=90, fontweight='bold')

plt.xticks(range(len(sat_counts_all)), sat_counts_all.index, 
           rotation=90, fontsize=7, ha='right')
plt.xlabel('Satellite / Sensor', fontsize=12, fontweight='bold')
plt.ylabel('Number of Studies', fontsize=12, fontweight='bold')
plt.title(f'All Satellite Sensors Frequency Distribution\n'
          f'(Total Unique Sensors: {total_unique_sensors} | Total Mentions: {total_mentions})', 
          fontsize=14, fontweight='bold', pad=20)
plt.grid(axis='y', linestyle='--', alpha=0.5, linewidth=0.5)

plt.subplots_adjust(bottom=0.25, top=0.92)

plt.tight_layout()
plt.savefig("Chart10.png", dpi=300, bbox_inches='tight')
plt.show()

# %%
# Chart 11 : All Countries - Premium Horizontal Bar Chart
all_countries_list = []
for nations in df['Nationality'].dropna():
    nation_list = [n.strip() for n in str(nations).split(',') if n.strip()]
    all_countries_list.extend(nation_list)

country_counts = pd.Series(all_countries_list).value_counts()

# Continent Mapping
continent_map = {
    # Asia
    'China': 'Asia', 'India': 'Asia', 'Iran': 'Asia', 'Japan': 'Asia', 
    'South Korea': 'Asia', 'Bangladesh': 'Asia', 'Indonesia': 'Asia', 
    'Thailand': 'Asia', 'Pakistan': 'Asia', 'Nepal': 'Asia', 'Taiwan': 'Asia', 
    'Malaysia': 'Asia', 'Philippines': 'Asia', 'Kazakhstan': 'Asia', 
    'Cyprus': 'Asia', 'Turkey': 'Asia', 'Lebanon': 'Asia', 'Russia': 'Asia',
    # Europe
    'Italy': 'Europe', 'Germany': 'Europe', 'UK': 'Europe', 'France': 'Europe', 
    'Netherlands': 'Europe', 'Switzerland': 'Europe', 'Spain': 'Europe', 
    'Greece': 'Europe', 'Bulgaria': 'Europe', 'Austria': 'Europe', 
    'Belgium': 'Europe', 'Norway': 'Europe', 'Portugal': 'Europe', 
    'Romania': 'Europe', 'Czech Republic': 'Europe', 'Hungary': 'Europe',
    # North America
    'USA': 'North America', 'Canada': 'North America', 'Mexico': 'North America',
    # South America
    'Brazil': 'South America', 'Colombia': 'South America', 'Chile': 'South America',
    # Africa
    'Nigeria': 'Africa', 'South Africa': 'Africa', 'Kenya': 'Africa', 
    'Morocco': 'Africa', 'Egypt': 'Africa', 'Ethiopia': 'Africa', 
    'Ghana': 'Africa', 'Algeria': 'Africa',
    # Oceania
    'Australia': 'Oceania', 'New Zealand': 'Oceania',
}

# Premium Colors For Continents
continent_colors = {
    'Asia': '#D32F2F',
    'Europe': '#1976D2',
    'North America': '#388E3C',
    'South America': '#7B1FA2',
    'Africa': '#F57C00',
    'Oceania': '#00838F',
}

country_counts_sorted = country_counts.sort_values(ascending=True)

# Assign Colors
bar_colors = []
continent_list = []
for country in country_counts_sorted.index:
    continent = continent_map.get(country, 'Other')
    continent_list.append(continent)
    bar_colors.append(continent_colors.get(continent, '#9E9E9E'))

# Dynamic Height
n_countries = len(country_counts_sorted)
fig_height = max(12, n_countries * 0.35)
fig_width = 14

fig, ax = plt.subplots(figsize=(fig_width, fig_height))

# Create Bars
bars = ax.barh(range(n_countries), 
               country_counts_sorted.values, 
               color=bar_colors, 
               edgecolor='white', 
               linewidth=1.2, 
               alpha=0.85,
               zorder=2)

# Add Value Labels
for i, (bar, count) in enumerate(zip(bars, country_counts_sorted.values)):
    ax.text(bar.get_width() + 0.5, 
            bar.get_y() + bar.get_height()/2, 
            str(int(count)), 
            va='center', 
            fontsize=8 if n_countries > 40 else 9, 
            fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.15', facecolor='white', alpha=0.7, edgecolor='none'))

# Y-axis
ax.set_yticks(range(n_countries))
ax.set_yticklabels(country_counts_sorted.index, fontsize=8 if n_countries > 40 else 9)

# X-axis
ax.set_xlabel('Number of Author Contributions', fontsize=12, fontweight='bold')
ax.set_xlim(0, country_counts_sorted.max() + (country_counts_sorted.max() * 0.12))

# Grid
ax.grid(axis='x', linestyle='--', alpha=0.4, zorder=0)
ax.set_axisbelow(True)

# Remove Top & Right Spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_visible(False)
ax.spines['bottom'].set_linewidth(1.2)

# Background
ax.set_facecolor('#FAFBFC')
fig.patch.set_facecolor('white')

# Legend
legend_elements = []
for continent, color in continent_colors.items():
    if continent in continent_list:
        legend_elements.append(Patch(facecolor=color, edgecolor='white', label=f'{continent}'))

ax.legend(handles=legend_elements, 
          loc='upper left', 
          bbox_to_anchor=(1.02, 1),
          frameon=True, 
          fancybox=True, 
          shadow=True,
          title='Continents',
          title_fontsize=11,
          fontsize=10)

# Continent Totals For Annotation
continent_totals = {}
for country, count in country_counts.items():
    continent = continent_map.get(country, 'Other')
    if continent != 'Other':
        continent_totals[continent] = continent_totals.get(continent, 0) + count

stats_text = f"Total Countries: {n_countries}\n"
stats_text += f"Total Contributions: {country_counts.sum()}\n"
stats_text += f"Total Review Papers: {len(df)}\n"
stats_text += "─" * 25 + "\n"
stats_text += "All Continents:\n"
for continent, total in sorted(continent_totals.items(), key=lambda x: x[1], reverse=True):
    stats_text += f"  {continent}: {total} ({total/country_counts.sum()*100:.1f}%)\n"

ax.text(1.02, 0.5, stats_text,
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment='center',
        bbox=dict(boxstyle='round', facecolor='#F0F4F8', edgecolor='#CCCCCC', alpha=0.9))

ax.set_title(f'Geographical Distribution of Research Contributions\n',
             fontsize=15, 
             fontweight='bold', 
             pad=25,
             loc='center')

plt.tight_layout()
plt.savefig("Chart11.png", dpi=300, bbox_inches='tight')
plt.show()

# %%
import pandas as pd
import matplotlib.pyplot as plt

# Excel File Path
file_path = "Article Review Final Edition.xlsx"

# Read Excel File
# Headers are located in row 3
df = pd.read_excel(
    file_path,
    sheet_name="Sheet1",
    header=2
)

# Remove completely empty rows
df = df.dropna(how="all")

# ---------------------------------------------
# Chart 12: Percentage Stacked Bar Chart
# Method Evolution
# ---------------------------------------------

START_YEAR = 2009
END_YEAR = 2025

# Create complete year range
all_years = list(range(START_YEAR, END_YEAR + 1))

# Keep rows with valid Year
df_complexity = df[df['Year'].notna()].copy()

# Convert Year to numeric
df_complexity['Year'] = pd.to_numeric(
    df_complexity['Year'],
    errors='coerce'
)

df_complexity = df_complexity.dropna(subset=['Year'])
df_complexity['Year'] = df_complexity['Year'].astype(int)

# Keep only selected years
df_complexity = df_complexity[
    (df_complexity['Year'] >= START_YEAR) &
    (df_complexity['Year'] <= END_YEAR)
].copy()


# ---------------------------------------------
# Categorize Methods
# ---------------------------------------------

def get_method_category(row):

    ml_val = str(
        row['Deep Learning | Machine Learning']
    ).strip().lower()

    # Deep Learning includes studies that contain
    # both Deep Learning and Machine Learning
    if 'deep learning' in ml_val:
        return 'Deep Learning'

    elif 'machine learning' in ml_val:
        return 'Machine Learning'

    else:
        return 'Traditional'


df_complexity['Method_Category'] = df_complexity.apply(
    get_method_category,
    axis=1
)


# ---------------------------------------------
# Create Method-by-Year Table
# ---------------------------------------------

method_by_year = pd.crosstab(
    df_complexity['Year'],
    df_complexity['Method_Category']
)

# Add missing years with zero values
method_by_year = method_by_year.reindex(
    all_years,
    fill_value=0
)

# Make sure all categories exist
for col in [
    'Traditional',
    'Machine Learning',
    'Deep Learning'
]:
    if col not in method_by_year.columns:
        method_by_year[col] = 0


# Reorder Columns
method_by_year = method_by_year[
    [
        'Traditional',
        'Machine Learning',
        'Deep Learning'
    ]
]


# ---------------------------------------------
# Convert Counts to Percentages
# ---------------------------------------------

method_pct = method_by_year.div(
    method_by_year.sum(axis=1),
    axis=0
) * 100

method_pct = method_pct.fillna(0)


# ---------------------------------------------
# Create Percentage Stacked Bar Chart
# ---------------------------------------------

fig, ax = plt.subplots(
    figsize=(16, 7)
)

method_pct.plot(
    kind='bar',
    stacked=True,
    ax=ax,
    color=[
        '#A0A0A0',   # Traditional
        '#FF8C42',   # Machine Learning
        '#4B7BB6'    # Deep Learning
    ],
    edgecolor='white',
    linewidth=0.6,
    width=0.8
)


# Axis Labels
ax.set_xlabel(
    'Year',
    fontsize=12,
    fontweight='bold'
)

ax.set_ylabel(
    'Percentage of Articles (%)',
    fontsize=12,
    fontweight='bold'
)


# Title
ax.set_title(
    'Methodological Shift in Disaster Remote Sensing (2009–2025)\n'
    'Percentage Stacked Bar Chart',
    fontsize=15,
    fontweight='bold',
    pad=20
)


# Y-axis Range
ax.set_ylim(0, 100)

# Y-axis Grid
ax.grid(
    axis='y',
    linestyle='--',
    alpha=0.3
)

ax.set_axisbelow(True)


# Legend
ax.legend(
    title='Method Type',
    bbox_to_anchor=(1.02, 1),
    loc='upper left',
    frameon=True
)


# X-axis Labels
ax.set_xticks(range(len(all_years)))
ax.set_xticklabels(
    all_years,
    rotation=45,
    ha='right'
)


# ---------------------------------------------
# Add Percentage Labels
# Only show labels for meaningful sections
# ---------------------------------------------

for container in ax.containers:

    labels = []

    for bar in container:

        height = bar.get_height()

        # Avoid showing 0% or very tiny labels
        if height >= 5:
            labels.append(f'{height:.0f}%')
        else:
            labels.append('')

    ax.bar_label(
        container,
        labels=labels,
        fontsize=8,
        fontweight='bold',
        label_type='center',
        color='white'
    )


plt.tight_layout()


# ---------------------------------------------
# Save Chart
# ---------------------------------------------

output_path = (
    "."
    "/Chart12.png"
)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches='tight'
)

plt.show()


# ---------------------------------------------
# Print Data Summary
# ---------------------------------------------

print("\nMethod Count by Year:")
print(method_by_year)

print("\nMethod Percentage by Year:")
print(method_pct.round(1))

print(
    f"\nChart saved at:\n{output_path}"
)

# %%
# Chart 13 : Distribution of All Author Nationalities
try:
    df = pd.read_excel(file_path, skiprows=2)
except FileNotFoundError:
    df = pd.read_csv("Article Review Final Edition.xlsx - Sheet1.csv", skiprows=2)

# Extract & Count Data
nationalities = df['Nationality'].dropna().astype(str)
all_nationalities = [item.strip() for sublist in nationalities.str.split(',') for item in sublist if item.strip()]
counts = pd.Series(all_nationalities).value_counts()

# Plot Donut Chart
plt.figure(figsize=(14, 8)) 

# Color Palette
colors = plt.cm.tab20(np.linspace(0, 1, 20))
colors = list(colors) * 3 

# Draw Pie
wedges, texts = plt.pie(
    counts.values, 
    labels=None,            
    startangle=90, 
    colors=colors,
    wedgeprops=dict(width=0.4, edgecolor='white', linewidth=1)
)

# Create Fully English Legend Labels
total_articles = sum(counts.values)
legend_labels = []
for country, value in counts.items():
    percent = (value / total_articles) * 100
    # The text is strictly in English now
    legend_labels.append(f"{country} ({value} Articles - {percent:.1f}%)")

# Add Legend Outside The Chart
plt.legend(
    wedges, 
    legend_labels,
    title="Nationalities & Counts",
    title_fontsize=12,
    loc="center left",
    bbox_to_anchor=(1, 0.5), 
    fontsize=10,
    ncol=2,                  
    frameon=False            
)

plt.title("Distribution of All Author Nationalities", fontsize=16, fontweight='bold', pad=20)

# Adjust Layout to Fit The Legend
plt.subplots_adjust(right=0.6) 
plt.savefig("Chart13.png", dpi=300, bbox_inches='tight')
plt.show()

# %%
# Chart 14 : Data Source Distribution with Percentages
df_data = df.copy()

df_data['Data'] = df_data['Data'].astype(str)

df_data['Data'] = (
    df_data['Data']
    .str.replace('&', ',', regex=False)
    .str.replace(' and ', ',', regex=False)
    .str.replace('/', ',', regex=False)
)

df_data['Data_List'] = df_data['Data'].str.split(',')
df_data_exploded = df_data.explode('Data_List')
df_data_exploded['Data_List'] = df_data_exploded['Data_List'].str.strip()

df_data_exploded = df_data_exploded[
    ~df_data_exploded['Data_List'].isin(['', '-', 'nan', 'None'])
]

data_counts = df_data_exploded['Data_List'].value_counts().sort_values(ascending=True)
total = data_counts.sum()
percentages = (data_counts / total * 100).round(1)

plt.figure(figsize=(12, 8))
colors = sns.color_palette("viridis", len(data_counts))

bars = plt.barh(data_counts.index, data_counts.values, color=colors)

for i, bar in enumerate(bars):
    width = bar.get_width()
    plt.text(
        width + 0.2,
        bar.get_y() + bar.get_height()/2,
        f'{int(width)} ({percentages.iloc[i]}%)',
        va='center',
        fontsize=10
    )

plt.title("Distribution of Remote Sensing Data Sources", fontsize=16, fontweight='bold')
plt.xlabel("Count", fontsize=12)
plt.ylabel("Data Source", fontsize=12)
plt.tight_layout()
plt.savefig("Chart14.png", dpi=300, bbox_inches='tight')
plt.show()

# %%
# Chart 15 : Journals Chart
journal_counts = df['Journal'].value_counts()

plt.figure(figsize=(14, 10))
# Using a diverse color palette similar to the provided image
colors = plt.cm.get_cmap('tab20').colors 

wedges, _ = plt.pie(journal_counts, 
                    startangle=90, 
                    colors=colors, 
                    wedgeprops={'edgecolor': 'white', 'linewidth': 0.5})

legend_labels = [f"{label}: {count}" for label, count in journal_counts.items()]
plt.legend(wedges, legend_labels,
           title="Journals & Article Count",
           loc="center left",
           bbox_to_anchor=(1, 0, 0.5, 1),
           fontsize=9,
           frameon=False)

plt.title("Distribution of Articles per Journal", fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()

plt.savefig("Chart15.png", dpi=300, bbox_inches='tight')
plt.show()

# %%
# Chart 16 : Research Gap Bubble Chart
df_cleaned = df.copy()
df_cleaned['Disaster'] = df_cleaned['Disaster'].astype(str).str.split(',')
df_cleaned = df_cleaned.explode('Disaster')
df_cleaned['Disaster'] = df_cleaned['Disaster'].str.strip()
df_cleaned = df_cleaned[df_cleaned['Disaster'] != 'nan']

gap_data = df_cleaned.groupby(['Year', 'Disaster']).size().reset_index(name='Article Count')

plt.figure(figsize=(15, 8))
sns.set_style("whitegrid")

sns.scatterplot(
    data=gap_data,
    x="Year",
    y="Disaster",
    size="Article Count",
    hue="Disaster",
    sizes=(100, 2500),
    alpha=0.6,
    palette="viridis",
    edgecolor="black",
    legend=False
)

plt.title("Research Gap Analysis: Disaster Types Studied Over Years", fontsize=18, fontweight='bold', pad=20)
plt.xlabel("Year", fontsize=14)
plt.ylabel("Disaster Type", fontsize=14)
plt.xticks(rotation=45, fontsize=12)
plt.yticks(fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig("Chart16.png", dpi=300, bbox_inches='tight')
plt.show()

# %%
# Chart 17 : Learning Methods
method_col = df.columns[10]

# Split methods by comma, explode into individual rows, and strip whitespace
methods = (
    df[method_col]
    .astype(str)
    .str.split(",")
    .explode()
    .str.strip()
)

# Filter out unwanted placeholder values and empty strings
unwanted_values = ['-', 'nan', 'NaN', '', 'None', 'none']
filtered_methods = methods[~methods.isin(unwanted_values)]

# Calculate frequency counts
method_counts = filtered_methods.value_counts()

# Group methods with only 1 occurrence into 'Others' category
top_methods = method_counts[method_counts > 1].copy()
others_count = method_counts[method_counts <= 1].sum()

if others_count > 0:
    top_methods['Others'] = others_count

# Visualization Settings
sns.set_theme(style="whitegrid")
plt.figure(figsize=(15, 8), dpi=300)

# Create Horizontal Bar Plot
ax = sns.barplot(
    x=top_methods.values, 
    y=top_methods.index, 
    palette="flare",
    edgecolor="black",
    linewidth=0.7
)

# Annotate bars with their respective counts
for i, v in enumerate(top_methods.values):
    ax.text(v + 0.5, i, str(int(v)), va='center', fontweight='bold', color='#333333')

# Final Touches: Titles and Labels
plt.title("Distribution of ML/DL Architectures in Reviewed Articles", fontsize=14, pad=20, fontweight='bold')
plt.xlabel("Number of Articles (Frequency)", fontsize=11)
plt.ylabel("Architectures / Methods", fontsize=11)

# Ensure enough space for annotations
plt.xlim(0, max(top_methods.values) + 5)

# Aesthetics cleanup
sns.despine(left=True, bottom=True)
plt.tight_layout()

plt.savefig("Chart17.png", dpi=300, bbox_inches='tight')
plt.show()

# %%
# Chart 18 : Type of Studies Chart
# Select the column
col = "Type of Study"

# Drop missing values
data = df[col].dropna()

# Split values by comma
expanded = data.str.split(",")

# Convert to one column
all_types = expanded.explode()

# Remove extra spaces
all_types = all_types.str.strip()

# Count each study type
counts = all_types.value_counts().sort_values(ascending=False)

# Set plot style
sns.set_style("whitegrid")
plt.figure(figsize=(12, 7))

# Create horizontal bar chart
ax = sns.barplot(
    x=counts.values,
    y=counts.index,
    palette="mako"
)

# Add count labels
for i, v in enumerate(counts.values):
    ax.text(v + 0.3, i, str(v), va='center', fontsize=11)

# Customize plot
plt.title("Distribution of Type of Study", fontsize=16, fontweight="bold")
plt.xlabel("Count", fontsize=12)
plt.ylabel("Type of Study", fontsize=12)

sns.despine()
plt.tight_layout()
plt.savefig("Chart18.png", dpi=300, bbox_inches='tight')
plt.show()

# %%
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re

# ============================================================
# 1. File path
# ============================================================
excel_path = Path(
    "Article Review Final Edition.xlsx"
)

out_dir = excel_path.parent

fig_path = out_dir / "Figure_7_radial_temporal_design_blue_orange_lower_both.png"

# ============================================================
# 2. Read Excel
# ============================================================
# Header is located in row 3
df = pd.read_excel(
    excel_path,
    sheet_name="Sheet1",
    header=2
)

# Keep only valid article rows
df = df.dropna(subset=["Number"]).copy()

# Methodology column
methodology = df["Methodology"].fillna("").astype(str)

# ============================================================
# 3. Helper functions
# ============================================================

def normalize_text(text):
    """
    Normalize Persian/Arabic characters and spaces.
    """
    text = str(text)

    return (
        text
        .replace("ي", "ی")
        .replace("ك", "ک")
        .replace("\u200c", " ")
        .replace("\xa0", " ")
        .strip()
    )


def extract_field(text, field_names):
    """
    Extract temporal-design information from Methodology.

    Supports:
    قبل/بعد:
    استفاده از قبل و بعد:

    Extraction stops before | or newline.
    """

    text = normalize_text(text)

    for field_name in field_names:

        pattern = (
            rf"{re.escape(field_name)}"
            rf"\s*:\s*"
            rf"([^\n\r|]*)"
        )

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        if match:
            return match.group(1).strip()

    return ""


def classify_temporal_design(line):
    """
    Classify temporal design into:
    1. Before and after / multitemporal
    2. Post event only / single time
    3. Not reported / unclear
    """

    s = normalize_text(line).lower()

    # --------------------------------------------------------
    # Missing / unclear information
    # --------------------------------------------------------
    if not s or s == "nan":
        return "Not reported / unclear"

    if any(
        k in s
        for k in [
            "ذکر نشده",
            "نامشخص",
            "مشخص نیست",
            "not reported",
            "unclear",
        ]
    ):
        return "Not reported / unclear"

    # --------------------------------------------------------
    # Explicitly both / multitemporal
    # --------------------------------------------------------
    if "هر دو" in s:
        return "Before and after / multitemporal"

    # --------------------------------------------------------
    # Post-event only / single-time
    # --------------------------------------------------------
    if any(
        k in s
        for k in [
            "خیر",
            "بدون نیاز به تصویر پیش",
            "بدون نیاز به تصاویر پیش",
            "تک زمانه",
            "تک‌زمانه",
            "فقط بعد",
            "فقط پس از",
            "فقط پس",
            "تنها پس از",
            "تنها بعد از",
            "فقط تصاویر پس از",
            "فقط تصویر پس از",
            "تصاویر پس از حادثه",
            "تصویر پس از حادثه",
            "post-event only",
            "single time",
            "single-time",
        ]
    ):
        return "Post event only / single time"

    # --------------------------------------------------------
    # Before + after / multitemporal
    # --------------------------------------------------------
    if any(
        k in s
        for k in [
            "بله",
            "قبل و بعد",
            "پیش و پس",
            "پیش و بعد",
            "پیش از",
            "قبل",
            "دوزمانه",
            "دو زمانه",
            "چندزمانه",
            "چند زمانه",
            "سری زمانی",
            "چند دوره",
            "multitemporal",
            "multi-temporal",
            "time series",
            "pre-event",
            "pre event",
            "before and after",
            "xbd",
        ]
    ):
        return "Before and after / multitemporal"

    return "Not reported / unclear"


# ============================================================
# 4. Extract temporal-design field
# ============================================================

temporal_lines = methodology.apply(
    lambda x: extract_field(
        x,
        [
            "قبل/بعد",
            "استفاده از قبل و بعد",
        ]
    )
)

# ============================================================
# 5. Fallback for rows without explicit field
# ============================================================
# If no explicit temporal field is found,
# classify based on the full Methodology text.

temporal_text_for_classification = temporal_lines.copy()

missing_field_mask = (
    temporal_text_for_classification
    .astype(str)
    .str.strip()
    .eq("")
)

temporal_text_for_classification.loc[
    missing_field_mask
] = methodology.loc[missing_field_mask]

# ============================================================
# 6. Classify temporal design
# ============================================================

temporal_categories = temporal_text_for_classification.apply(
    classify_temporal_design
)

# Store results in dataframe
df["Temporal_Field"] = temporal_lines
df["Temporal_Category"] = temporal_categories

# ============================================================
# 7. Count categories
# ============================================================

category_order = [
    "Before and after / multitemporal",
    "Not reported / unclear",
    "Post event only / single time",
]

counts = (
    temporal_categories
    .value_counts()
    .reindex(
        category_order,
        fill_value=0
    )
)

total = counts.sum()

if total > 0:
    percentages = counts / total * 100
else:
    percentages = counts.astype(float)

# ============================================================
# 8. Print summary
# ============================================================

print("\n" + "=" * 60)
print("TEMPORAL DESIGN SUMMARY")
print("=" * 60)

summary_table = pd.DataFrame({
    "Count": counts,
    "Percentage": percentages.round(1)
})

print(summary_table)

print("\nTotal studies:", total)

# ============================================================
# 9. Plot radial chart
# ============================================================

fig = plt.figure(
    figsize=(9.5, 8.5)
)

ax = fig.add_subplot(
    111,
    polar=True
)

# Start from top
ax.set_theta_offset(np.pi / 2)

# Clockwise direction
ax.set_theta_direction(-1)

# Radial positions
radii = np.arange(
    len(counts),
    0,
    -1
)

bar_height = 0.55

# ============================================================
# 10. Colors
# ============================================================

colors = {
    "Before and after / multitemporal": "#4B7BB6",
    "Not reported / unclear": "#BFBFBF",
    "Post event only / single time": "#FF8C42",
}

# ============================================================
# 11. Draw radial bars
# ============================================================

for radius, category in zip(
    radii,
    counts.index
):

    value = counts[category]
    pct = percentages[category]

    # Arc width based on percentage
    width = (
        2 * np.pi * (pct / 100)
        if total > 0
        else 0
    )

    # Draw radial arc
    ax.bar(
        x=0,
        height=bar_height,
        width=width,
        bottom=radius,
        align="edge",
        color=colors[category],
        edgecolor="white",
        linewidth=2,
    )

    # --------------------------------------------------------
    # Category label
    # --------------------------------------------------------
    ax.text(
        -0.10,
        radius + bar_height / 2,
        category,
        ha="right",
        va="center",
        fontsize=11,
        transform=ax.transData,
    )

    # --------------------------------------------------------
    # Numeric label
    # --------------------------------------------------------
    end_angle = width

    label_angle = (
        end_angle + 0.12
        if width > 0
        else 0.12
    )

    label_radius = (
        radius + bar_height / 2
    )

    ax.text(
        label_angle,
        label_radius,
        f"{int(value)} studies\n{pct:.1f}%",
        ha="left",
        va="center",
        fontsize=10,
        fontweight="bold",
        clip_on=False,
    )

# ============================================================
# 12. Center title
# ============================================================

ax.text(
    0.5,
    0.455,
    "Temporal Design\n"
    "Reported in the\n"
    "Methodology Section",
    ha="center",
    va="center",
    fontsize=16,
    fontweight="bold",
    linespacing=1.4,
    transform=ax.transAxes,
)

# ============================================================
# 13. Clean figure
# ============================================================

ax.set_axis_off()

fig.subplots_adjust(
    left=0.02,
    right=0.98,
    top=0.98,
    bottom=0.02
)

# ============================================================
# 14. Save figure
# ============================================================

plt.savefig(
    fig_path,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()

# ============================================================
# 15. Final output
# ============================================================

print("\nSaved to:")
print(fig_path)

print("\nCounts:")
print(counts)

print("\nPercentages:")
print(
    percentages.round(1)
)

# ============================================================
# 16. Detailed classification table
# ============================================================

result_table = df[
    [
        "Number",
        "Title",
        "Temporal_Field",
        "Temporal_Category",
    ]
].copy()

print("\nDetailed classification:")
print(
    result_table.to_string(
        index=False
    )
)

# %%
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re

# ============================================================
# 1. File path
# ============================================================
excel_path = Path(
    "Article Review Final Edition.xlsx"
)

out_dir = excel_path.parent

fig_8a_path = out_dir / "Figure_8a_100_percent_stacked_bar.png"
fig_8b_path = out_dir / "Figure_8b_colored_bar_chart.png"


# ============================================================
# 2. Read Excel
# ============================================================
# Header is located in row 3
df = pd.read_excel(
    excel_path,
    sheet_name="Sheet1",
    header=2
)

# Keep only valid article rows
df = df.dropna(subset=["Number"]).copy()

# Methodology column
methodology = df["Methodology"].fillna("").astype(str)


# ============================================================
# 3. Helper functions
# ============================================================

def normalize_text(text):
    """
    Normalize Persian/Arabic characters and spaces.
    """
    text = str(text)

    return (
        text
        .replace("ي", "ی")
        .replace("ك", "ک")
        .replace("\u200c", " ")
        .replace("\xa0", " ")
        .strip()
    )


def extract_field(text, field_names):
    """
    Extract a specific field from Methodology text.

    Stops extraction at:
    - |
    - newline
    """

    text = normalize_text(text)

    for field_name in field_names:

        pattern = (
            rf"{re.escape(field_name)}"
            rf"\s*:\s*"
            rf"([^\n\r|]*)"
        )

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        if match:
            return match.group(1).strip()

    return ""


# ============================================================
# 4. Extract evaluation metric field
# ============================================================

eval_lines = methodology.apply(
    lambda x: extract_field(
        x,
        [
            "معیار ارزیابی",
            "معیارهای ارزیابی",
            "Evaluation metric",
            "Evaluation metrics",
        ]
    )
)


# ============================================================
# 5. Evaluation reporting status
# ============================================================

def classify_evaluation_status(line):
    """
    Determine whether evaluation metrics were reported.
    """

    s = normalize_text(line).lower()

    # Missing
    if not s or s == "nan":
        return "Not reported / unclear"

    # Explicitly not reported
    not_reported_phrases = [
        "ذکر نشده",
        "معیار دقیق ذکر نشده",
        "معیار کمی ذکر نشده",
        "معیارهای دقیق ذکر نشده",
        "معیار مشخصی ذکر نشده",
        "معیار مشخص ذکر نشده",
        "گزارش نشده",
        "نامشخص",
        "مشخص نیست",
        "not reported",
        "not specified",
        "unclear",
    ]

    if any(
        phrase in s
        for phrase in not_reported_phrases
    ):
        return "Not reported / unclear"

    return "Reported / described"


status_order = [
    "Reported / described",
    "Not reported / unclear",
]

status_categories = eval_lines.apply(
    classify_evaluation_status
)

status_counts = (
    status_categories
    .value_counts()
    .reindex(
        status_order,
        fill_value=0
    )
)

total_studies = len(df)

status_percentages = (
    status_counts / status_counts.sum() * 100
    if status_counts.sum() > 0
    else status_counts.astype(float)
)


# ============================================================
# 6. Store status in dataframe
# ============================================================

df["Evaluation_Field"] = eval_lines
df["Evaluation_Status"] = status_categories


# ============================================================
# 7. Figure 8a: 100% stacked bar
# ============================================================

fig, ax = plt.subplots(
    figsize=(9, 2.8)
)

colors_8a = [
    "#2E86AB",
    "#F18F01",
]

left = 0

for label, count, pct, color in zip(
    status_counts.index,
    status_counts.values,
    status_percentages.values,
    colors_8a
):

    ax.barh(
        ["Evaluation metric reporting"],
        [pct],
        left=left,
        color=color,
        label=f"{label}: {count} ({pct:.0f}%)",
        height=0.48,
        edgecolor="white",
        linewidth=1.2
    )

    # Only display text if section is large enough
    if pct >= 5:
        ax.text(
            left + pct / 2,
            0,
            f"{int(count)}\n{pct:.0f}%",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="white"
        )

    left += pct


ax.set_xlim(0, 100)

ax.set_xlabel(
    "Percentage of reviewed studies",
    fontsize=11,
    fontweight="bold"
)

ax.set_title(
    "Evaluation Metric Reporting Status",
    fontsize=15,
    fontweight="bold",
    pad=14
)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.35),
    ncol=2,
    frameon=False,
    fontsize=10
)

ax.grid(
    axis="x",
    alpha=0.25,
    linestyle="--"
)

ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_visible(False)

ax.tick_params(
    axis="y",
    length=0
)

plt.tight_layout()

plt.savefig(
    fig_8a_path,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()


# ============================================================
# 8. Evaluation metric frequency
# ============================================================

metric_patterns = {

    "Overall Accuracy / OA": (
        r"\bOA\b"
        r"|Overall Accuracy"
        r"|overall accuracy"
        r"|صحت کلی"
        r"|دقت کلی"
        r"|\bAccuracy\b"
    ),

    "F1-score / F-measure": (
        r"F1[- ]?score"
        r"|F1 Score"
        r"|F-score"
        r"|F measure"
        r"|F-measure"
        r"|F5-score"
        r"|balanced F1"
        r"|\bF1\b"
    ),

    "Precision": (
        r"\bPrecision\b"
        r"|precision"
    ),

    "Recall": (
        r"\bRecall\b"
        r"|recall"
        r"|Sensitivity"
        r"|sensitivity"
    ),

    "Kappa": (
        r"\bKappa\b"
        r"|kappa"
        r"|کاپا"
        r"|\bKC\b"
        r"|Cohen'?s Kappa"
    ),

    "IoU / Jaccard": (
        r"\bIoU\b"
        r"|Intersection over Union"
        r"|Jaccard"
        r"|LMIoU"
        r"|CMIoU"
        r"|mIoU"
    ),

    "Producer's / User's Accuracy": (
        r"Producer'?s Accuracy"
        r"|User'?s Accuracy"
        r"|\bPA\b"
        r"|\bUA\b"
        r"|صحت تولیدکننده"
        r"|صحت کاربر"
    ),

    "RMSE": (
        r"\bRMSE\b"
        r"|Root Mean Square Error"
    ),

    "Error-based metrics": (
        r"\bFPR\b"
        r"|\bFNR\b"
        r"|False Positive Rate"
        r"|False Negative Rate"
        r"|False Alarm"
        r"|Missed Alarm"
        r"|Total Error"
        r"|Omission Error"
        r"|Commission Error"
    ),

    "MAE": (
        r"\bMAE\b"
        r"|Mean Absolute Error"
    ),

    "AUC / ROC": (
        r"\bAUC\b"
        r"|\bROC\b"
        r"|AUC[- ]ROC"
        r"|ROC curve"
    ),

    "Completeness / Correctness": (
        r"Completeness"
        r"|Correctness"
        r"|completeness"
        r"|correctness"
    ),
}


# ============================================================
# 9. Count evaluation metrics
# ============================================================

metric_counts = {}

for metric, pattern in metric_patterns.items():

    metric_counts[metric] = (
        eval_lines
        .str.contains(
            pattern,
            case=False,
            regex=True,
            na=False
        )
        .sum()
    )


metric_counts = pd.Series(
    metric_counts,
    dtype=int
)

# Remove metrics with zero occurrence
metric_counts = metric_counts[
    metric_counts > 0
]

# Sort descending
metric_counts = metric_counts.sort_values(
    ascending=False
)

# Percentage based on all reviewed articles
metric_percentages = (
    metric_counts / total_studies * 100
)


# ============================================================
# 10. Figure 8b: Colored bar chart
# ============================================================

fig, ax = plt.subplots(
    figsize=(12, 6.5)
)

# Different color for each bar
bar_colors = plt.cm.tab20(
    np.linspace(
        0,
        1,
        len(metric_counts)
    )
)

bars = ax.bar(
    metric_counts.index,
    metric_counts.values,
    color=bar_colors,
    edgecolor="white",
    linewidth=1.2
)


ax.set_ylabel(
    "Number of reviewed studies",
    fontsize=11,
    fontweight="bold"
)

ax.set_xlabel(
    "Evaluation metrics",
    fontsize=11,
    fontweight="bold"
)

ax.set_title(
    "Frequency of Evaluation Metrics Reported in Reviewed Studies",
    fontsize=15,
    fontweight="bold",
    pad=14
)

ax.grid(
    axis="y",
    alpha=0.25,
    linestyle="--"
)

ax.set_axisbelow(True)

ax.tick_params(
    axis="x",
    rotation=45
)

for label in ax.get_xticklabels():
    label.set_ha("right")


# ============================================================
# 11. Add count and percentage labels
# ============================================================

for bar, count, pct in zip(
    bars,
    metric_counts.values,
    metric_percentages.values
):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.35,
        f"{int(count)}\n{pct:.0f}%",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold"
    )


# Add some vertical space for labels
if len(metric_counts) > 0:

    max_value = metric_counts.max()

    ax.set_ylim(
        0,
        max_value * 1.18
    )


ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()

plt.savefig(
    fig_8b_path,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()


# ============================================================
# 12. Print outputs
# ============================================================

print("\n" + "=" * 65)
print("FIGURE 8 - EVALUATION METRICS SUMMARY")
print("=" * 65)

print("\nFigure 8a saved to:")
print(fig_8a_path)

print("\nFigure 8b saved to:")
print(fig_8b_path)


print("\n" + "-" * 65)
print("Evaluation reporting status counts:")
print("-" * 65)

print(status_counts)


print("\n" + "-" * 65)
print("Evaluation reporting status percentages:")
print("-" * 65)

print(
    status_percentages.round(1)
)


print("\n" + "-" * 65)
print("Evaluation metric counts:")
print("-" * 65)

print(metric_counts)


print("\n" + "-" * 65)
print("Evaluation metric percentages:")
print("-" * 65)

print(
    metric_percentages.round(1)
)


# ============================================================
# 13. Summary tables
# ============================================================

status_summary = pd.DataFrame({
    "Count": status_counts,
    "Percentage": status_percentages.round(1)
})

metric_summary = pd.DataFrame({
    "Count": metric_counts,
    "Percentage_of_all_studies": metric_percentages.round(1)
})


print("\n" + "=" * 65)
print("STATUS SUMMARY TABLE")
print("=" * 65)

print(status_summary)


print("\n" + "=" * 65)
print("METRIC SUMMARY TABLE")
print("=" * 65)

print(metric_summary)


# ============================================================
# 14. Detailed article-level output
# ============================================================

result_table = df[
    [
        "Number",
        "Title",
        "Evaluation_Field",
        "Evaluation_Status"
    ]
].copy()


print("\n" + "=" * 65)
print("DETAILED ARTICLE-LEVEL CLASSIFICATION")
print("=" * 65)

print(
    result_table.to_string(
        index=False
    )
)

# %%
import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# 1. File path
# ============================================================

excel_path = Path(
    "Article Review Final Edition.xlsx"
)

out_dir = excel_path.parent

fig_path = (
    out_dir
    / "Figure_pre_post_imagery_by_disaster_split_multihazard_final_labels_bold_axes.png"
)


# ============================================================
# 2. Read Excel
# ============================================================

df = pd.read_excel(
    excel_path,
    sheet_name="Sheet1",
    header=2
)

# Keep valid article rows
df = df.dropna(subset=["Number"]).copy()


# ============================================================
# 3. Helper functions
# ============================================================

def normalize_text(text):
    """
    Normalize Persian/Arabic characters and spaces.
    """
    text = str(text)

    return (
        text
        .replace("ي", "ی")
        .replace("ك", "ک")
        .replace("\u200c", " ")
        .replace("\xa0", " ")
        .strip()
    )


def extract_field(text, field_names):
    """
    Extract a field from Methodology.

    Supports multiple possible field names.
    Stops at | or newline.
    """

    text = normalize_text(text)

    for field_name in field_names:

        pattern = (
            rf"{re.escape(field_name)}"
            rf"\s*:\s*"
            rf"([^\n\r|]*)"
        )

        match = re.search(
            pattern,
            text,
            flags=re.IGNORECASE
        )

        if match:
            return match.group(1).strip()

    return ""


# ============================================================
# 4. Temporal-design classification
# ============================================================

def classify_temporal_design(line):
    """
    Classify use of pre-/post-disaster imagery.
    """

    s = normalize_text(line).lower()

    # --------------------------------------------------------
    # Missing / unclear
    # --------------------------------------------------------
    if not s or s == "nan":
        return "Not reported / unclear"

    if any(
        k in s
        for k in [
            "ذکر نشده",
            "نامشخص",
            "مشخص نیست",
            "not reported",
            "unclear",
        ]
    ):
        return "Not reported / unclear"

    # --------------------------------------------------------
    # Explicit both / multitemporal
    # --------------------------------------------------------
    if "هر دو" in s:
        return "Pre-/post-disaster imagery used"

    # --------------------------------------------------------
    # No pre-disaster imagery
    # --------------------------------------------------------
    if any(
        k in s
        for k in [
            "خیر",
            "بدون نیاز به تصویر پیش",
            "بدون نیاز به تصاویر پیش",
            "تک زمانه",
            "تک‌زمانه",
            "فقط بعد",
            "فقط پس از",
            "فقط پس",
            "تنها پس از",
            "تنها بعد از",
            "فقط تصاویر پس از",
            "فقط تصویر پس از",
            "post-event only",
            "single time",
            "single-time",
        ]
    ):
        return "No pre-disaster imagery\n(post-event only)"

    # --------------------------------------------------------
    # Pre + post / multitemporal
    # --------------------------------------------------------
    if any(
        k in s
        for k in [
            "بله",
            "قبل و بعد",
            "پیش و پس",
            "پیش و بعد",
            "پیش از",
            "قبل",
            "دوزمانه",
            "دو زمانه",
            "چندزمانه",
            "چند زمانه",
            "سری زمانی",
            "چند دوره",
            "multitemporal",
            "multi-temporal",
            "time series",
            "pre-event",
            "pre event",
            "before and after",
            "xbd",
        ]
    ):
        return "Pre-/post-disaster imagery used"

    return "Not reported / unclear"


# ============================================================
# 5. Disaster-type splitting
# ============================================================

def split_disaster_types(text):
    """
    Split multi-hazard disaster descriptions into separate
    hazard categories.
    """

    s = normalize_text(text).lower()

    if not s or s in ["nan", "-"]:
        return ["Other / unspecified"]

    hazards = []

    # Earthquake
    if any(
        k in s
        for k in [
            "earthquake",
            "زلزله",
            "seismic",
        ]
    ):
        hazards.append("Earthquake")

    # Flood
    if any(
        k in s
        for k in [
            "flood",
            "flooding",
            "سیل",
            "سیلاب",
        ]
    ):
        hazards.append("Flood")

    # Storm / wind hazards
    if any(
        k in s
        for k in [
            "hurricane",
            "tornado",
            "cyclone",
            "storm",
            "typhoon",
            "windstorm",
            "طوفان",
            "گردباد",
        ]
    ):
        hazards.append("Storm and Wind Hazards")

    # Wildfire / fire
    if (
        "wildfire" in s
        or "forest fire" in s
        or "bushfire" in s
        or re.search(r"\bfire\b", s)
        or "آتش سوزی" in s
        or "آتش‌سوزی" in s
    ):
        hazards.append("Wildfire")

    # Landslide
    if any(
        k in s
        for k in [
            "landslide",
            "landslide",
            "زمین لغزش",
            "زمین‌لغزش",
            "رانش زمین",
        ]
    ):
        hazards.append("Landslide")

    # Tsunami
    if any(
        k in s
        for k in [
            "tsunami",
            "سونامی",
        ]
    ):
        hazards.append("Tsunami")

    # Drought
    if any(
        k in s
        for k in [
            "drought",
            "خشکسالی",
        ]
    ):
        hazards.append("Drought")

    # Remove duplicate hazard names
    hazards = list(dict.fromkeys(hazards))

    if hazards:
        return hazards

    # --------------------------------------------------------
    # Non-hazard / general categories
    # --------------------------------------------------------
    if any(
        k in s
        for k in [
            "change detection",
            "تشخیص تغییر",
            "change",
        ]
    ):
        return ["Change Detection"]

    if any(
        k in s
        for k in [
            "no special disaster",
            "no spatial disaster",
            "no specific disaster",
        ]
    ):
        return ["No Special Disaster"]

    return ["Other / unspecified"]


# ============================================================
# 6. Extract temporal field for each article
# ============================================================

temporal_lines = df["Methodology"].fillna("").astype(str).apply(
    lambda x: extract_field(
        x,
        [
            "قبل/بعد",
            "استفاده از قبل و بعد",
        ]
    )
)


# ============================================================
# 7. Fallback for articles without explicit field
# ============================================================

methodology_text = df["Methodology"].fillna("").astype(str)

temporal_text_for_classification = temporal_lines.copy()

missing_temporal_field = (
    temporal_text_for_classification
    .astype(str)
    .str.strip()
    .eq("")
)

temporal_text_for_classification.loc[
    missing_temporal_field
] = methodology_text.loc[missing_temporal_field]


# ============================================================
# 8. Create expanded study-hazard dataset
# ============================================================

expanded_rows = []

for idx, row in df.iterrows():

    disaster_list = split_disaster_types(
        row["Disaster"]
    )

    temporal_category = classify_temporal_design(
        temporal_text_for_classification.loc[idx]
    )

    for disaster in disaster_list:

        expanded_rows.append(
            {
                "Number": row["Number"],
                "Disaster Type": disaster,
                "Temporal Design": temporal_category
            }
        )


plot_df = pd.DataFrame(
    expanded_rows
)


# ============================================================
# 9. Category order
# ============================================================

category_order = [
    "Pre-/post-disaster imagery used",
    "No pre-disaster imagery\n(post-event only)",
    "Not reported / unclear",
]


# ============================================================
# 10. Crosstab
# ============================================================

crosstab = pd.crosstab(
    plot_df["Disaster Type"],
    plot_df["Temporal Design"]
)

crosstab = crosstab.reindex(
    columns=category_order,
    fill_value=0
)

# Total study-hazard instances by disaster
crosstab["Total"] = crosstab.sum(
    axis=1
)

# Sort so larger categories appear at top
# because barh plots bottom-to-top
crosstab = crosstab.sort_values(
    "Total",
    ascending=True
)

crosstab = crosstab.drop(
    columns="Total"
)


# ============================================================
# 11. Plot stacked horizontal bar chart
# ============================================================

fig, ax = plt.subplots(
    figsize=(12.5, 8)
)

left = np.zeros(
    len(crosstab)
)

colors = [
    "#4B7BB6",
    "#FF8C42",
    "#BFBFBF",
]


for col, color in zip(
    crosstab.columns,
    colors
):

    bars = ax.barh(
        crosstab.index,
        crosstab[col].values,
        left=left,
        label=col,
        color=color,
        edgecolor="white",
        linewidth=1.0
    )

    # --------------------------------------------------------
    # Labels inside bar segments
    # --------------------------------------------------------
    for i, (bar, value) in enumerate(
        zip(
            bars,
            crosstab[col].values
        )
    ):

        if value > 0:

            x_position = (
                left[i]
                + value / 2
            )

            ax.text(
                x_position,
                bar.get_y()
                + bar.get_height() / 2,
                str(int(value)),
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="white"
            )

    left += crosstab[col].values


# ============================================================
# 12. Axis labels
# ============================================================

ax.set_xlabel(
    "Number of study–hazard instances",
    fontsize=14,
    fontweight="bold"
)

ax.set_ylabel(
    "Disaster type",
    fontsize=14,
    fontweight="bold"
)


# ============================================================
# 13. Title
# ============================================================

ax.set_title(
    "Use of Pre-/Post-disaster Imagery by Disaster Type",
    fontsize=15,
    fontweight="bold",
    pad=14
)


# ============================================================
# 14. Grid and styling
# ============================================================

ax.grid(
    axis="x",
    alpha=0.25,
    linestyle="--"
)

ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Bold disaster labels
for label in ax.get_yticklabels():
    label.set_fontweight("bold")
    label.set_fontsize(11)

# X-axis font
ax.tick_params(
    axis="x",
    labelsize=11
)


# ============================================================
# 15. Legend
# ============================================================

ax.legend(
    title="Temporal design",
    loc="upper center",
    bbox_to_anchor=(0.5, -0.12),
    ncol=3,
    frameon=False,
    fontsize=10,
    title_fontsize=11
)


# ============================================================
# 16. Layout and save
# ============================================================

plt.tight_layout()

plt.savefig(
    fig_path,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()


# ============================================================
# 17. Print outputs
# ============================================================

print("\n" + "=" * 70)
print("PRE-/POST-DISASTER IMAGERY BY DISASTER TYPE")
print("=" * 70)

print("\nSaved to:")
print(fig_path)

print("\nCrosstab:")
print(crosstab)


# ============================================================
# 18. Print totals
# ============================================================

print("\n" + "-" * 70)
print("Total study-hazard instances by disaster type:")
print("-" * 70)

print(
    crosstab.sum(axis=1)
    .sort_values(ascending=False)
)


print("\n" + "-" * 70)
print("Total by temporal design:")
print("-" * 70)

print(
    crosstab.sum(axis=0)
)


# ============================================================
# 19. Detailed expanded table
# ============================================================

print("\n" + "-" * 70)
print("Expanded study-hazard table:")
print("-" * 70)

print(
    plot_df.to_string(
        index=False
    )
)
